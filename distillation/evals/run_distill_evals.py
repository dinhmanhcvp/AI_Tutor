"""Distillation quality eval (spec 6.3): ``python distillation/evals/run_distill_evals.py``.

Runs Stages 2-6 on 10 synthetic segments, offline. Stage 0/1 output is given directly and the
extraction model is scripted (including bad answers), so this measures the gates, not a real model.
Exit code 1 when any metric misses its threshold.
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from distillation.adapters.llm.mock_align import HANDLERS as ALIGN_HANDLERS
from distillation.adapters.llm.mock_llm import MockLLMAdapter
from distillation.adapters.ocr import MockOCRAdapter
from distillation.backend_bridge import PreVerifiedProblem  # also puts backend on sys.path
from distillation.config import DistillationSettings
from distillation.evals import golden
from distillation.schemas.raw import IngestArtifact, OCRResult, ProsodyStats, TranscriptSegment, VideoMetadata
from distillation.stages.base import PipelineContext
from distillation.stages.s1_asr_prosody import ASRStageOutput
from distillation.stages.s2_keyframe_ocr import KeyframeOCRStage
from distillation.stages.s3_align_prune import AlignPruneStage
from distillation.stages.s4_extract_pedagogy import ExtractPedagogyStage
from distillation.stages.s5_verify_sanitize import VerifySanitizeStage
from distillation.stages.s6_index_export import PROBLEMS_FILE, JobExport, export_assets
from distillation.state_db import StateDB

from app.schemas.problem import ProblemBank
from app.tools.distilled_knowledge import MisconceptionLookup, StyleExample

SECONDS = 45  # one sampled frame per second; the board gains a line every 15 s


def _frames(lines: list[str]) -> Iterator[tuple[int, float, np.ndarray]]:
    for second in range(SECONDS):
        frame = np.full((320, 480, 3), 245, dtype=np.uint8)
        for row, text in enumerate(lines[: 1 + second // 15]):
            cv2.putText(frame, text, (25, 55 + row * 55), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (15, 15, 20), 2)
        yield second, float(second), frame


def _run_sample(index: int, settings: DistillationSettings, state_db: StateDB) -> tuple[JobExport, int, int]:
    a, b, x = golden.EQUATIONS[index]
    lines = golden.board_lines(a, b, x)
    teacher = f"src_{index % 3 + 1:02d}"
    sha = hashlib.sha256(str(index).encode()).hexdigest()
    video = settings.workspace_dir / f"sample_{index}.mp4"  # never read: frames are in memory
    job, _ = state_db.get_or_create_job(
        video_sha256=sha, video_path=video, source_teacher_id=teacher, subject="math", stage_names=("s2_keyframe_ocr",)
    )
    meta = VideoMetadata(duration_sec=SECONDS, width=480, height=320, fps=1.0, frame_count=SECONDS, file_size_bytes=1)
    context = PipelineContext(
        settings=settings, state_db=state_db, video_path=video, source_teacher_id=teacher, subject="math", job=job
    )
    speech = [
        f"Thầy {golden.NAME} viết đề: {a} ích cộng {b} bằng {a * x + b}.",
        f"Chuyển số này sang phải, được {a} ích bằng {a * x}.",
        f"Vậy ích bằng {x}. {golden.AD}, gọi {golden.PHONE}.",
    ]
    asr = ASRStageOutput(
        job_id=job.job_id,
        audio_wav_path=str(video),
        segments=[TranscriptSegment(start_sec=n * 15 + 1, end_sec=n * 15 + 10, text=t) for n, t in enumerate(speech)],
        prosody=ProsodyStats(speaking_rate_wpm=120.0, post_question_pause_sec=1.2, turn_word_count=12.0),
    )
    context.artifacts["s0_ingest"] = IngestArtifact(
        job_id=job.job_id, video_path=str(video), video_sha256=sha, source_teacher_id=teacher,
        subject="math", audio_wav_path=str(video), metadata=meta, chat_messages=[],
    )
    context.artifacts["s1_asr_prosody"] = asr

    ocr = MockOCRAdapter([OCRResult(board_latex_lines=lines[: n + 1]) for n in range(len(lines))])
    keyframes, _images = KeyframeOCRStage(ocr_adapter=ocr, settings=settings).process_frame_stream(
        _frames(lines), job_id=job.job_id, frames_output_dir=settings.frames_dir,
        total_video_frames=SECONDS, settings=settings,
    )
    context.artifacts["s2_keyframe_ocr"] = keyframes
    llm = MockLLMAdapter({**ALIGN_HANDLERS, "extract_pedagogy": lambda _data: golden.llm_output(index)})
    for stage in (AlignPruneStage(llm, settings), ExtractPedagogyStage(llm), VerifySanitizeStage()):
        context.artifacts[stage.stage_name] = stage.execute(context).artifact
    export = JobExport(
        assets=context.artifacts["s5_verify_sanitize"],
        asr=asr,
        segments=context.artifacts["s4_extract_pedagogy"].segments,
    )
    return export, len(keyframes.keyframes), keyframes.total_frames_sampled


def _items(out: Path, name: str, key: str = "items") -> list[dict]:
    path = out / name
    return json.loads(path.read_text(encoding="utf-8"))[key] if path.is_file() else []


def _accepts(model: type, item: dict) -> bool:
    try:
        model.model_validate(item)
        return True
    except ValueError:
        return False


def evaluate(workdir: Path) -> dict[str, float]:
    settings = DistillationSettings(
        workspace_dir=workdir / "workspace", distilled_output_dir=workdir / "unused",
        asr_provider="mock", ocr_provider="mock", llm_provider="mock", forbidden_terms=[golden.NAME],
    )
    settings.ensure_workspace_dirs()
    state_db = StateDB(settings.resolved_checkpoints_db_path)
    runs = [_run_sample(i, settings, state_db) for i in range(len(golden.EQUATIONS))]
    jobs = [job for job, _, _ in runs]
    out = workdir / "distilled"
    export_assets(jobs, out, min_sources=1)

    # Math accuracy against the hand labels, over everything that passed Stage 5.
    math = [c.latex for j in jobs for c in j.assets.claims]
    math += [m.verified_counterexample_latex for j in jobs for m in j.assets.misconceptions]
    math += [
        " ".join([p.options[p.correct_option], *(s.latex for s in p.verified_steps)])
        for j in jobs for p in j.assets.problems
    ]
    wrong = sum(any(bad in (text or "") for bad in golden.BAD_MATH) for text in math)

    # Leaks: planted strings found anywhere in the exported files or the verified assets.
    published = b"\n".join(p.read_bytes() for p in out.rglob("*") if p.is_file())
    published += "\n".join(j.assets.model_dump_json() for j in jobs).encode("utf-8")
    haystack = published.decode("utf-8", errors="ignore").casefold()
    leaked = sum(secret.casefold() in haystack for secret in golden.SECRETS)

    # Compatibility: each exported item must be accepted by the backend reader for its file.
    styles = _items(out, "style_cards.json")
    nodes = _items(out, "misconception_graph.json")
    lexicon = _items(out, "math_tts_lexicon.json")
    problems = _items(out, PROBLEMS_FILE, "problems")
    accepted = sum(_accepts(StyleExample, card) for card in styles)
    accepted += len(MisconceptionLookup(out))
    accepted += sum(
        isinstance(e.get("latex_pattern"), str) and isinstance(e.get("spoken_vi"), str)
        and isinstance(e.get("approved"), bool)
        for e in lexicon
    )
    accepted += sum(_accepts(PreVerifiedProblem, p) for p in problems)
    if problems and not _accepts(ProblemBank, {"problems": problems}):
        accepted -= len(problems)
    total = len(styles) + len(nodes) + len(lexicon) + len(problems)
    # An empty export must not score 100%: every kind of asset has to be present.
    complete = all((styles, nodes, lexicon, problems, math))

    return {
        "keyframe_reduction": 1 - sum(k for _, k, _ in runs) / sum(n for _, _, n in runs),
        "math_accuracy": 1 - wrong / len(math) if complete else 0.0,
        "leak_rate": leaked / len(golden.SECRETS),
        "schema_compat": accepted / total if complete else 0.0,
    }


# name -> (label, threshold text, passes)
THRESHOLDS = {
    "keyframe_reduction": ("Keyframe Reduction Ratio", ">= 90%", lambda v: v >= 0.90),
    "math_accuracy": ("Exported Math Accuracy", "100%", lambda v: v == 1.0),
    "leak_rate": ("PII / Ad / Fingerprint Leak Rate", "0%", lambda v: v == 0.0),
    "schema_compat": ("Backend Schema Compatibility", "100%", lambda v: v == 1.0),
}


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        metrics = evaluate(Path(tmp))
    failed = False
    print(f"{'Chỉ số':<34}{'Đo được':>9}  {'Ngưỡng':<8}Kết quả")
    for name, (label, threshold, passes) in THRESHOLDS.items():
        ok = passes(metrics[name])
        failed |= not ok
        print(f"{label:<34}{metrics[name]:>9.1%}  {threshold:<8}{'PASS' if ok else 'FAIL'}")
    print("EVAL:", "FAIL" if failed else "PASS")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
