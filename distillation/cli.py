"""Command line for lecture distillation: ``python -m distillation.cli``."""

from __future__ import annotations

import csv
import json
import sys
import unicodedata
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any, Optional

import typer
from pydantic import ValidationError
from rich.console import Console

from distillation import pipeline as pipelines
from distillation.adapters.llm import ExternalUsage, ProviderError
from distillation.backend_bridge import PreVerifiedProblem
from distillation.config import DistillationSettings
from distillation.deidentify import Deidentifier
from distillation.schemas.distilled import MisconceptionNode
from distillation.schemas.raw import BoundingBox, ROIConfig, VideoJob, validate_source_teacher_id
from distillation.schemas.review import (
    CorruptDecisionsError,
    CorruptPendingQueueError,
    PendingTheoryQueue,
    ReviewDecisionRecord,
    TheoryItemType,
    load_pending_queue,
    load_review_decisions,
    misconception_content_hash,
    problem_content_hash,
    save_review_decisions,
)
from distillation.stages.s0_ingest import IngestError, MissingAudioStreamError, compute_file_sha256
from distillation.stages.s1_asr_prosody import ASRStageOutput
from distillation.stages.s4_extract_pedagogy import ExtractionStageOutput
from distillation.stages.s5_verify_sanitize import VerifiedAssets
from distillation.stages.s6_index_export import ExportError, JobExport, export_assets
from distillation.state_db import StateDB

app = typer.Typer(add_completion=False, no_args_is_help=True, pretty_exceptions_enable=False,
                  help="Chưng cất bài giảng thành tài sản sư phạm.")
_ASSETS = ("claims", "style_cards", "misconceptions", "pronunciations", "problems")


class CliError(Exception):
    """A problem the user can fix; the message is shown as is."""


def _say(settings: Optional[DistillationSettings], text: str) -> None:
    """The only output path: forbidden names and API keys never reach the terminal."""
    if settings is not None:
        text = Deidentifier(settings.forbidden_terms).scrub_names(text)
        for secret in (settings.llm_api_key, settings.vision_ocr_api_key):
            if secret:
                text = text.replace(secret, "***")
    Console().print(text, markup=False, highlight=False, soft_wrap=True)


def _explain(exc: Exception) -> str:
    if isinstance(exc, (CliError, NotImplementedError, ProviderError)):
        return str(exc)
    if isinstance(exc, MissingAudioStreamError):
        return "Video không có tiếng."
    if isinstance(exc, IngestError):
        return f"Không đọc được video hoặc tệp chat: {exc}"
    if isinstance(exc, ExportError):
        return f"Không xuất được: {exc}"
    return f"Lỗi {type(exc).__name__}: {str(exc)[:300]}"


@contextmanager
def _friendly(**overrides: Any) -> Iterator[DistillationSettings]:
    """Yield settings; turn any failure into one sentence and exit code 1."""
    settings = None
    try:
        try:
            settings = DistillationSettings(**overrides)
        except ValidationError as exc:  # its message would echo .env values
            fields = ", ".join(sorted({".".join(map(str, e["loc"])) or "cấu hình" for e in exc.errors()}))
            raise CliError(f"Cấu hình sai ở: {fields}.") from None
        except Exception:
            raise CliError("Không đọc được cấu hình (.env hoặc biến môi trường).") from None
        yield settings
    except typer.Exit:
        raise
    except Exception as exc:
        _say(settings, _explain(exc))
        raise typer.Exit(1) from None


def _mock(enabled: bool) -> dict[str, str]:
    return {"asr_provider": "mock", "ocr_provider": "mock", "llm_provider": "mock"} if enabled else {}


def _say_usage(settings: DistillationSettings, usage: ExternalUsage) -> None:
    if usage.calls:
        _say(settings, f"Gọi ngoài: {usage.calls} lần, token vào {usage.prompt_tokens}, ra {usage.output_tokens}.")


def _box(text: str) -> BoundingBox:
    try:
        x1, y1, x2, y2 = (int(part) for part in text.split(","))
        return BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)
    except ValueError:
        raise CliError(f"Vùng '{text}' sai: cần x1,y1,x2,y2 là số nguyên không âm, x1 < x2 và y1 < y2.") from None


def _check_inputs(video: Path, teacher_id: str, roi: ROIConfig, chat: Optional[Path]) -> None:
    if not video.is_file():
        raise CliError(f"Không tìm thấy video: {video}")
    if chat is not None and not chat.is_file():
        raise CliError(f"Không tìm thấy tệp chat: {chat}")
    try:
        validate_source_teacher_id(teacher_id)
    except ValueError:
        raise CliError("teacher-id phải có dạng ẩn danh src_NN, ví dụ src_01.") from None
    if roi.board_bbox is not None:
        import cv2

        capture = cv2.VideoCapture(str(video))
        width, height = (int(capture.get(p)) for p in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
        capture.release()
        if width and (roi.board_bbox.x2 > width or roi.board_bbox.y2 > height):
            raise CliError(f"Vùng --roi vượt ra ngoài khung hình {width}x{height}.")


@app.command()
def run(
    video: Annotated[Path, typer.Option(help="Tệp video bài giảng.")],
    teacher_id: Annotated[str, typer.Option(help="Mã nguồn ẩn danh src_NN.")],
    subject: Annotated[str, typer.Option(help="Môn học.")],
    roi: Annotated[Optional[str], typer.Option(help="Vùng bảng x1,y1,x2,y2.")] = None,
    exclude: Annotated[Optional[list[str]], typer.Option(help="Vùng loại trừ, lặp được.")] = None,
    chat: Annotated[Optional[Path], typer.Option(help="JSON chat phát lại.")] = None,
    mock: Annotated[bool, typer.Option("--mock", help="Chạy offline bằng mock.")] = False,
) -> None:
    """Chưng cất một video; chạy lại thì nối tiếp từ checkpoint."""
    with _friendly(**_mock(mock)) as settings:
        config = ROIConfig(board_bbox=_box(roi) if roi else None, exclude_bboxes=[_box(b) for b in exclude or []])
        _check_inputs(video, teacher_id, config, chat)
        pipeline = pipelines.build_pipeline(settings)
        try:
            result = pipeline.run(
                video, source_teacher_id=teacher_id, subject=subject, roi_config=config, chat_replay_path=chat
            )
            _say(settings, f"Xong {result.job_id}: chạy {len(result.executed_stages)} stage, "
                           f"bỏ qua {len(result.skipped_stages)}.")
        finally:
            _say_usage(settings, pipeline.usage)


@app.command()
def batch(
    manifest: Annotated[Path, typer.Option(help="CSV có cột video,teacher_id,subject[,roi,exclude].")],
    mock: Annotated[bool, typer.Option("--mock", help="Chạy offline bằng mock.")] = False,
) -> None:
    """Chưng cất nhiều video; video hỏng không dừng cả lô."""
    with _friendly(**_mock(mock)) as settings:
        if not manifest.is_file():
            raise CliError(f"Không tìm thấy manifest: {manifest}")
        with manifest.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not {"video", "teacher_id", "subject"} <= set(reader.fieldnames or []):
                raise CliError("Manifest phải có dòng tiêu đề video,teacher_id,subject.")
            # A misspelt "exclude" column would silently send unmasked video out.
            if unknown := set(reader.fieldnames) - {"video", "teacher_id", "subject", "roi", "exclude"}:
                raise CliError(f"Manifest có cột lạ: {sorted(unknown)}. Chỉ nhận video,teacher_id,subject,roi,exclude.")
            rows = list(reader)
        pipeline = pipelines.build_pipeline(settings)
        done = skipped = failed = 0
        for number, row in enumerate(rows, start=1):
            try:
                if None in row:
                    raise CliError('Dòng thừa ô: vùng có dấu phẩy phải đặt trong ngoặc kép, ví dụ "0,0,100,100".')
                video = manifest.parent / (row["video"] or "").strip()
                teacher_id = (row["teacher_id"] or "").strip()
                # Parsed before anything runs: a bad region must never mean an unmasked video.
                regions = {}
                if board := (row.get("roi") or "").strip():
                    regions["board_bbox"] = _box(board)
                if masks := [m for m in (row.get("exclude") or "").split(";") if m.strip()]:
                    regions["exclude_bboxes"] = [_box(m) for m in masks]
                _check_inputs(video, teacher_id, ROIConfig(**regions), None)
                # A rerun must not wipe the ROI/chat given to an earlier `run`.
                known = pipeline.state_db.get_job_by_sha256(compute_file_sha256(video))
                config = known.roi_config if known else None
                if regions:
                    config = (config or ROIConfig()).model_copy(update=regions)
                result = pipeline.run(
                    video,
                    source_teacher_id=teacher_id,
                    subject=(row["subject"] or "").strip(),
                    roi_config=config,
                    chat_replay_path=known.chat_replay_path if known else None,
                )
            except Exception as exc:  # one bad video never stops the batch
                failed += 1
                _say(settings, f"Dòng {number}: HỎNG. {_explain(exc)}")
                continue
            if result.executed_stages:
                done += 1
                _say(settings, f"Dòng {number}: xong {result.job_id}.")
            else:
                skipped += 1
                _say(settings, f"Dòng {number}: bỏ qua {result.job_id} (đã xong).")
        _say(settings, f"Tổng kết: {done} xong, {skipped} bỏ qua, {failed} hỏng.")
        _say_usage(settings, pipeline.usage)
        if failed:
            raise typer.Exit(1)


def _artifact(state_db: StateDB, job: VideoJob, stage: str) -> Optional[Path]:
    checkpoint = state_db.get_stage(job.job_id, stage)
    if checkpoint is None or checkpoint.status != "DONE" or not checkpoint.artifact_path:
        return None
    path = Path(checkpoint.artifact_path)
    return path if path.is_file() else None


def _state_db(settings: DistillationSettings) -> StateDB:
    return StateDB(settings.resolved_checkpoints_db_path)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_interactive_stdin(stream: Any = None) -> bool:
    target = sys.stdin if stream is None else stream
    if target is None or getattr(target, "closed", True):
        return False
    try:
        if target.isatty():
            return True
    except Exception:
        return False
    return False


def _pending_entries(queue: PendingTheoryQueue) -> list[tuple[TheoryItemType, Any, str]]:
    seen: set[str] = set()
    entries: list[tuple[TheoryItemType, Any, str]] = []
    for node in queue.misconceptions:
        digest = misconception_content_hash(node)
        if digest not in seen:
            seen.add(digest)
            entries.append(("misconception", node, digest))
    for problem in queue.problems:
        digest = problem_content_hash(problem)
        if digest not in seen:
            seen.add(digest)
            entries.append(("problem", problem, digest))
    return entries


def _undecided_count(
    settings: DistillationSettings,
    job_id: str,
    assets: VerifiedAssets,
    decisions: Optional[Mapping[str, ReviewDecisionRecord]],
) -> int:
    pending_path = settings.review_dir / f"{job_id}_pending.json"
    if not pending_path.is_file():
        return assets.pending_count
    queue = load_pending_queue(pending_path)
    entries = _pending_entries(queue)
    if decisions is None:
        return len(entries)
    return sum(1 for _, _, digest in entries if digest not in decisions)


def _format_misconception_vi(index: int, total: int, node: MisconceptionNode) -> str:
    symptoms = "; ".join(s for s in node.student_symptom_patterns if s.strip()) or "(không có)"
    lines = [
        f"[{index}/{total}] LỖI SAI LÝ THUYẾT ({node.subject} / {node.topic_tag})",
        f"  Tên lỗi sai: {node.trap_name}",
        f"  Biểu hiện: {symptoms}",
        f"  Nguyên nhân: {node.root_cause}",
        f"  Cách gỡ: {node.intuitive_remediation}",
    ]
    if node.verified_counterexample_latex:
        lines.append(f"  Phản ví dụ: {node.verified_counterexample_latex}")
    return "\n".join(lines)


def _format_problem_vi(index: int, total: int, problem: PreVerifiedProblem) -> str:
    lines = [
        f"[{index}/{total}] BÀI TẬP LÝ THUYẾT ({problem.subject} / {problem.topic_tag}, độ khó {problem.difficulty})",
        f"  Đề bài: {problem.statement_latex}",
        "  Phương án:",
    ]
    for key in ("A", "B", "C", "D"):
        lines.append(f"    {key}. {problem.options[key]}")
    lines.append(f"  Đáp án đúng: {problem.correct_option} (phương án bẫy: {problem.trap_option})")
    lines.append(f"  Giải thích bẫy: {problem.trap_explanation}")
    lines.append("  Lưu ý: SymPy chưa kiểm đáp án này, hãy tự kiểm trước khi duyệt.")
    for step_idx, step in enumerate(problem.verified_steps, start=1):
        lines.append(f"  Bước {step_idx}: {step.latex} — {step.key_point}")
    return "\n".join(lines)


@app.command()
def status() -> None:
    """Tiến độ từng job, số mục qua cổng, chờ duyệt và số bị cách ly."""
    with _friendly() as settings:
        state_db = _state_db(settings)
        jobs = state_db.list_jobs()
        if not jobs:
            _say(settings, "Chưa có job nào.")
        decisions_path = settings.review_dir / "decisions.json"
        decisions: Optional[dict[str, ReviewDecisionRecord]] = None
        decisions_corrupt = False
        try:
            decisions = load_review_decisions(decisions_path)
        except CorruptDecisionsError:
            decisions_corrupt = True
        for job in jobs:
            stages = state_db.list_stages(job.job_id)
            line = f"{job.job_id}  {job.status}  {sum(s.status == 'DONE' for s in stages)}/{len(stages)} stage"
            failed = [s.stage_name for s in stages if s.status == "FAILED"]
            if failed:
                line += f"  lỗi ở {', '.join(failed)}"
            path = _artifact(state_db, job, "s5_verify_sanitize")
            if path is not None:
                try:
                    assets = VerifiedAssets.model_validate_json(path.read_text(encoding="utf-8"))
                    passed = sum(len(getattr(assets, name)) for name in _ASSETS)
                    waiting = _undecided_count(settings, job.job_id, assets, decisions)
                    line += f"  qua cổng {passed}, chờ duyệt {waiting}, cách ly {assets.rejected_count}"
                except ValueError:
                    line += "  artifact s5 hỏng"
            if decisions_corrupt:
                line += "  decisions.json hỏng"
            _say(settings, line)


@app.command("review-pending")
def review_pending(job_id: Annotated[str, typer.Option(help="Mã job.")]) -> None:
    """Duyệt tương tác từng lỗi sai và bài tập lý thuyết đang chờ của job."""
    with _friendly() as settings:
        if _state_db(settings).get_job(job_id) is None:
            raise CliError(f"Không có job {job_id}.")
        decisions_path = settings.review_dir / "decisions.json"
        try:
            decisions = load_review_decisions(decisions_path)
        except CorruptDecisionsError:
            raise CliError("Tệp quyết định decisions.json bị hỏng; không ghi đè.") from None

        pending_path = settings.review_dir / f"{job_id}_pending.json"
        if not pending_path.is_file():
            raise CliError(f"Chưa có tệp chờ duyệt cho {job_id}; hãy chạy lại video này.")
        try:
            queue = load_pending_queue(pending_path)
        except CorruptPendingQueueError:
            raise CliError(f"Tệp chờ duyệt của {job_id} bị hỏng.") from None

        undecided = [entry for entry in _pending_entries(queue) if entry[2] not in decisions]
        if not undecided:
            _say(settings, "Không có mục nào chờ duyệt.")
            return
        if not _is_interactive_stdin():
            raise CliError("Không có stdin tương tác; thoát mà không tự duyệt.")

        approved_now = rejected_now = 0
        total = len(undecided)
        quit_requested = False
        for index, (item_type, item, digest) in enumerate(undecided, start=1):
            if item_type == "misconception":
                _say(settings, _format_misconception_vi(index, total, item))
            else:
                _say(settings, _format_problem_vi(index, total, item))

            while True:
                _say(settings, "Chọn [d]uyệt / [b]ỏ / để [s]au / [t]hoát:")
                raw_line = sys.stdin.readline()
                if raw_line == "":
                    quit_requested = True
                    break
                choice = unicodedata.normalize("NFC", raw_line).strip().casefold()
                if choice in ("d", "duyet", "duyệt", "y", "yes", "a", "approve"):
                    decisions[digest] = ReviewDecisionRecord(
                        decision="approved", item_type=item_type, updated_at=_utc_now_iso()
                    )
                    save_review_decisions(decisions_path, decisions)
                    approved_now += 1
                    break
                if choice in ("b", "bo", "bỏ", "n", "no", "r", "reject", "x", "xoa", "xóa"):
                    decisions[digest] = ReviewDecisionRecord(
                        decision="rejected", item_type=item_type, updated_at=_utc_now_iso()
                    )
                    save_review_decisions(decisions_path, decisions)
                    rejected_now += 1
                    break
                if choice in ("s", "sau", "de sau", "để sau", "skip", "later"):
                    break
                if choice in ("t", "thoat", "thoát", "q", "quit", "exit"):
                    quit_requested = True
                    break
                _say(settings, "Lựa chọn không hợp lệ. Nhập d (duyệt), b (bỏ), s (để sau) hoặc t (thoát).")
            if quit_requested:
                break

        remaining = sum(1 for _, _, digest in undecided if digest not in decisions)
        _say(settings, f"Đã lưu quyết định: duyệt {approved_now}, bỏ {rejected_now}, còn {remaining} chưa quyết.")


@app.command("review-quarantine")
def review_quarantine(job_id: Annotated[str, typer.Option(help="Mã job.")]) -> None:
    """In các mục bị cách ly (chỉ đọc)."""
    with _friendly() as settings:
        if _state_db(settings).get_job(job_id) is None:
            raise CliError(f"Không có job {job_id}.")
        path = settings.quarantine_dir / f"{job_id}_rejected.json"
        records = json.loads(path.read_text(encoding="utf-8"))["rejected"] if path.is_file() else []
        records = Deidentifier(settings.forbidden_terms).redact(records)
        _say(settings, f"{len(records)} mục bị cách ly.")
        for record in records:
            _say(settings, json.dumps(record, ensure_ascii=False))


@app.command("export-to-tutor")
def export_to_tutor(
    out: Annotated[Optional[Path], typer.Option(help="Thư mục đích.")] = None,
    min_sources: Annotated[Optional[int], typer.Option(min=1, help="Số nguồn tối thiểu.")] = None,
    allow_mock: Annotated[bool, typer.Option("--allow-mock", help="Xuất cả job chạy bằng mock (nội dung giả).")] = False,
) -> None:
    """Gộp mọi job đã xong và xuất cho gia sư."""
    with _friendly() as settings:
        try:
            decisions = load_review_decisions(settings.review_dir / "decisions.json")
        except CorruptDecisionsError:
            raise CliError("Tệp quyết định decisions.json bị hỏng.") from None

        state_db = _state_db(settings)
        jobs: list[JobExport] = []
        pending_queues: list[PendingTheoryQueue] = []
        refused = 0
        for job in state_db.list_jobs():
            if job.status != "DONE":
                continue
            paths = [_artifact(state_db, job, s) for s in ("s5_verify_sanitize", "s1_asr_prosody", "s4_extract_pedagogy")]
            stamp = settings.artifacts_dir / job.job_id / pipelines.TERMS_FILE
            pending_path = settings.review_dir / f"{job.job_id}_pending.json"
            if (
                None in paths
                or not stamp.is_file()
                or stamp.read_text() != pipelines.terms_fingerprint(settings)
                or not pending_path.is_file()
            ):
                refused += 1
                _say(settings, f"Từ chối {job.job_id}: thiếu kết quả hoặc forbidden_terms đã đổi. Hãy chạy lại video này.")
                continue
            mark = settings.artifacts_dir / job.job_id / pipelines.MOCK_FILE
            if not allow_mock and (not mark.is_file() or mark.read_text(encoding="utf-8") != "[]"):
                refused += 1
                _say(settings, f"Từ chối {job.job_id}: chạy bằng provider mock hoặc không rõ nguồn gốc. "
                               "Chỉ dùng --allow-mock để thử nghiệm.")
                continue
            try:
                pending_queue = load_pending_queue(pending_path)
            except CorruptPendingQueueError:
                refused += 1
                _say(settings, f"Từ chối {job.job_id}: tệp chờ duyệt bị hỏng. Hãy chạy lại video này.")
                continue
            assets, asr, extraction = (p.read_text(encoding="utf-8") for p in paths)
            jobs.append(JobExport(
                assets=VerifiedAssets.model_validate_json(assets),
                asr=ASRStageOutput.model_validate_json(asr),
                segments=ExtractionStageOutput.model_validate_json(extraction).segments,
            ))
            pending_queues.append(pending_queue)
        if not jobs:
            raise CliError("Không có job nào xuất được.")
        target = out or settings.distilled_output_dir
        report = export_assets(
            jobs,
            target,
            min_sources=min_sources or settings.min_distinct_teacher_sources,
            pending_queues=pending_queues,
            decisions=decisions,
            forbidden_terms=settings.forbidden_terms,
        )
        _say(settings, f"Đã xuất {len(jobs)} job vào {report.out_dir}: {report.counts}")
        for note in report.warnings + report.conflicts:
            _say(settings, f"- {note}")
        if refused:
            raise typer.Exit(1)


def main() -> None:
    for stream in (sys.stdout, sys.stderr):  # a cp1252 pipe cannot encode Vietnamese
        stream.reconfigure(encoding="utf-8", errors="replace")
    app()


if __name__ == "__main__":
    main()
