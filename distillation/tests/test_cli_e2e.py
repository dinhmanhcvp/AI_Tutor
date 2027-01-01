"""End to end through the real CLI: run -> export -> read back with the backend readers."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import cv2
import pytest
from typer.testing import CliRunner

from distillation.tests.conftest import PROJECT_ROOT, render_board_frame, write_sine_wav
from distillation import cli, pipeline
from distillation.adapters.ocr import MockOCRAdapter
from distillation.backend_bridge import PreVerifiedProblem  # noqa: F401  (puts backend on sys.path)
from distillation.config import resolve_ffmpeg_binary
from distillation.schemas.raw import OCRResult, ROIConfig, TranscriptSegment
from distillation.stages.s1_asr_prosody import MockASR

from app.schemas.problem import ProblemBank
from app.tools.distilled_knowledge import MisconceptionLookup, StyleRetriever

NAME, PHONE = "Zorblat Quyxen", "0912345678"
STEPS = ["2x + 3 = 7", "2x = 4", "x = 2"]


def make_video(path: Path) -> Path:
    raw, wav = path.with_suffix(".avi"), path.with_suffix(".wav")
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"MJPG"), 2.0, (480, 320))
    for index in range(40):
        writer.write(render_board_frame(STEPS[: 1 + int(index / 2 // 7)]))
    writer.release()
    write_sine_wav(wav, duration_sec=20.0, sample_rate=16000)
    subprocess.run([resolve_ffmpeg_binary(), "-y", "-i", str(raw), "-i", str(wav), "-c:v", "mpeg4",
                    "-c:a", "aac", "-shortest", str(path)], check=True, capture_output=True, timeout=60)
    return path


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("WORKSPACE_DIR", str(tmp_path / "workspace"))
    monkeypatch.setenv("DISTILLED_OUTPUT_DIR", str(tmp_path / "never_used"))
    monkeypatch.setenv("FORBIDDEN_TERMS", json.dumps([NAME]))
    speech = [
        (1, 6, f"Thầy {NAME} lưu ý hai ích cộng ba bằng bảy."),
        (8, 13, f"Gọi thầy {NAME} số {PHONE} nhé, hai ích bằng bốn."),
        (15, 19, "Vậy ích bằng hai."),
    ]
    segments = [TranscriptSegment(start_sec=a, end_sec=b, text=t) for a, b, t in speech]
    boards = [OCRResult(board_latex_lines=STEPS[: n + 1]) for n in range(3)]
    monkeypatch.setattr(pipeline, "build_asr_adapter", lambda settings: MockASR(segments))
    monkeypatch.setattr(pipeline, "build_ocr_adapter", lambda settings: MockOCRAdapter(boards))
    return tmp_path


def invoke(*args):
    result = CliRunner().invoke(cli.app, [str(a) for a in args])
    assert NAME not in result.output and "Traceback" not in result.output
    return result


def test_run_export_and_resume(env):
    video = make_video(env / "lecture.mp4")
    args = ("run", "--video", video, "--teacher-id", "src_01", "--subject", "math", "--mock")
    first = invoke(*args)
    assert first.exit_code == 0, first.output
    assert "chạy 7 stage" in first.output
    assert "bỏ qua 7" in invoke(*args).output

    (env / "manifest.csv").write_text(
        "video,teacher_id,subject\nmissing.mp4,src_02,math\nlecture.mp4,src_01,math\n", encoding="utf-8"
    )
    batch = invoke("batch", "--manifest", env / "manifest.csv", "--mock")
    assert batch.exit_code == 1 and "0 xong, 1 bỏ qua, 1 hỏng" in batch.output, batch.output

    state = invoke("status")
    assert state.exit_code == 0 and "7/7 stage" in state.output, state.output
    job_id = state.output.split()[0]
    review = invoke("review-quarantine", "--job-id", job_id)
    assert review.exit_code == 0 and PHONE not in review.output, review.output

    out = env / "distilled"
    mock_refused = invoke("export-to-tutor", "--out", out, "--min-sources", 1)
    assert mock_refused.exit_code == 1 and "mock" in mock_refused.output and not out.exists()
    assert invoke("export-to-tutor", "--out", out, "--allow-mock").exit_code == 1  # default needs 3 sources
    export = invoke("export-to-tutor", "--out", out, "--min-sources", 1, "--allow-mock")
    assert export.exit_code == 0, export.output

    bank_files = list(out.glob("*problem*.json"))
    assert len(bank_files) == 1
    assert ProblemBank.model_validate_json(bank_files[0].read_text(encoding="utf-8")).problems
    assert StyleRetriever(out).search("STEP_EXPLANATION", "Vừa viết xong một bước mới", "math")
    assert len(MisconceptionLookup(out)) >= 0 and (out / "misconception_graph.json").is_file()
    assert (out / "math_tts_lexicon.json").is_file()
    for path in out.rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            assert NAME.encode() not in data and PHONE.encode() not in data, path.name

    os.environ["FORBIDDEN_TERMS"] = json.dumps([NAME, "Another Brand"])  # restored by monkeypatch
    stale = invoke("export-to-tutor", "--out", env / "stale", "--min-sources", 1)
    assert stale.exit_code == 1 and "chạy lại" in stale.output and not (env / "stale").exists()


def test_user_errors_are_one_sentence(env):
    base = ("--teacher-id", "src_01", "--subject", "math")
    video = env / "v.mp4"
    video.write_bytes(b"not a video")
    for args in (
        ("run", "--video", env / "none.mp4", *base),
        ("run", "--video", video, *base),
        ("run", "--video", video, "--roi", "5,5,1,1", *base),
        ("review-quarantine", "--job-id", "job_none"),
    ):
        result = invoke(*args)
        assert result.exit_code == 1 and len(result.output.strip().splitlines()) == 1, result.output


def test_unknown_provider_is_refused(env, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "real")
    video = env / "v.mp4"
    video.write_bytes(b"x")
    result = invoke("run", "--video", video, "--teacher-id", "src_01", "--subject", "math")
    assert result.exit_code == 1 and "Phase 4" in result.output


def test_cp1252_console(env):
    child = {**os.environ, "PYTHONIOENCODING": "cp1252"}
    child.pop("PYTHONUTF8", None)
    proc = subprocess.run(
        [__import__("sys").executable, "-m", "distillation.cli", "status"],
        cwd=PROJECT_ROOT, env=child, capture_output=True, timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Chưa có job nào." in proc.stdout.decode("utf-8")


def test_batch_regions(env, monkeypatch):
    for name in ("a.mp4", "b.mp4"):
        (env / name).write_bytes(name.encode())
    calls = []

    class Fake:
        usage = cli.ExternalUsage()
        known = None

        class state_db:
            @staticmethod
            def get_job_by_sha256(sha):
                return Fake.known

        def run(self, video, **kwargs):
            calls.append(kwargs["roi_config"])
            return SimpleNamespace(job_id="job", executed_stages=[1])

    monkeypatch.setattr(pipeline, "build_pipeline", lambda settings: Fake())

    def batch(header, *rows):
        manifest = env / "m.csv"
        manifest.write_text("\n".join((header, *rows)), encoding="utf-8")
        calls.clear()
        return invoke("batch", "--manifest", manifest, "--mock")

    full = "video,teacher_id,subject,roi,exclude"
    assert batch(full, 'a.mp4,src_01,math,,"1,2,3,4; 5,6,7,8;"').exit_code == 0
    assert calls == [ROIConfig(exclude_bboxes=[cli._box("1,2,3,4"), cli._box("5,6,7,8")])]

    old = ROIConfig(board_bbox=cli._box("0,0,9,9"), exclude_bboxes=[cli._box("1,1,2,2")])
    Fake.known = SimpleNamespace(roi_config=old, chat_replay_path=None)
    batch(full, 'a.mp4,src_01,math,"0,0,5,5",', 'b.mp4,src_01,math,,"3,3,4,4"')
    assert calls == [old.model_copy(update={"board_bbox": cli._box("0,0,5,5")}),
                     old.model_copy(update={"exclude_bboxes": [cli._box("3,3,4,4")]})]
    assert batch("video,teacher_id,subject", "a.mp4,src_01,math").exit_code == 0 and calls == [old]

    Fake.known = None
    bad = batch(full, 'a.mp4,src_01,math,,"1,2,3,4;5,6"', "a.mp4,src_01,math,,1,2,3,4", "b.mp4,src_01,math,,")
    assert bad.exit_code == 1 and "1 xong, 0 bỏ qua, 2 hỏng" in bad.output and "ngoặc kép" in bad.output
    assert calls == [None]
    typo = batch("video,teacher_id,subject,excludes", 'a.mp4,src_01,math,"1,2,3,4"')
    assert typo.exit_code != 0 and "excludes" in typo.output and calls == []
