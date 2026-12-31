"""Tests for SQLite checkpointing, Stage 3 crash/resume without rerunning ASR/OCR, and missing artifacts."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from distillation.adapters.ocr import MockOCRAdapter
from distillation.pipeline import DistillationPipeline
from distillation.schemas.raw import BoundingBox, ROIConfig
from distillation.stages.base import BasePipelineStage, PipelineContext, StageExecutionResult
from distillation.stages.s1_asr_prosody import MockASR
from distillation.state_db import StateDB, atomic_write_json
from distillation.tests.conftest import make_test_settings, synthesize_lecture_mp4


class InjectableClock:
    """Deterministic monotonic UTC clock for fast checkpoint timestamp testing."""

    def __init__(self) -> None:
        self.current = datetime(2026, 12, 30, 12, 0, 0, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        now = self.current
        self.current = now + timedelta(seconds=1)
        return now


class SimulatedStage3AlignStage(BasePipelineStage):
    """Injected Stage 3 test double that can fail on first attempt and succeed on resume."""

    stage_name = "s3_align_prune"

    def __init__(self, *, fail_first: bool = True) -> None:
        self.fail_first = fail_first
        self.attempts = 0

    def load_cached(self, artifact_path: Path) -> dict[str, Any]:
        return json.loads(artifact_path.read_text(encoding="utf-8"))

    def execute(self, context: PipelineContext) -> StageExecutionResult:
        self.attempts += 1
        assert "s0_ingest" in context.artifacts
        assert "s1_asr_prosody" in context.artifacts
        assert "s2_keyframe_ocr" in context.artifacts

        if self.fail_first and self.attempts == 1:
            raise RuntimeError("Simulated Stage 3 crash during alignment")

        asr_out = context.artifacts["s1_asr_prosody"]
        kf_out = context.artifacts["s2_keyframe_ocr"]
        payload = {
            "job_id": context.require_job().job_id,
            "aligned_segments": len(asr_out.segments),
            "aligned_keyframes": len(kf_out.keyframes),
        }
        return StageExecutionResult(
            artifact=payload,
            artifact_path=context.stage_artifact_path(self.stage_name),
        )


def test_crash_at_injected_stage3_resumes_without_rerunning_asr_or_ocr(tmp_path: Path) -> None:
    """Crash at Stage 3 -> resume must skip Stages 0, 1, 2 with zero extra ASR/OCR calls."""
    video_path = synthesize_lecture_mp4(
        tmp_path / "lecture.mp4",
        with_audio=True,
        fps=2.0,
        duration_sec=6,
    )
    roi_cfg = ROIConfig(
        board_bbox=BoundingBox(x1=0, y1=0, x2=480, y2=320),
        exclude_bboxes=[BoundingBox(x1=340, y1=200, x2=470, y2=310)],
    )

    settings = make_test_settings(tmp_path)
    clock = InjectableClock()
    state_db = StateDB(settings.resolved_checkpoints_db_path, clock=clock)
    mock_asr = MockASR()
    mock_ocr = MockOCRAdapter()
    flaky_s3 = SimulatedStage3AlignStage(fail_first=True)

    pipeline = DistillationPipeline(
        settings=settings,
        state_db=state_db,
        asr_adapter=mock_asr,
        ocr_adapter=mock_ocr,
        extra_stages=[flaky_s3],
    )

    with pytest.raises(RuntimeError, match="Simulated Stage 3 crash"):
        pipeline.run(
            video_path,
            source_teacher_id="src_01",
            subject="math_9",
            roi_config=roi_cfg,
        )

    asr_calls_after_first_run = mock_asr.call_count
    ocr_calls_after_first_run = mock_ocr.call_count
    assert asr_calls_after_first_run == 1
    assert ocr_calls_after_first_run >= 1

    jobs = state_db.list_jobs()
    assert len(jobs) == 1
    failed_job = jobs[0]
    assert failed_job.status == "FAILED"
    assert state_db.get_stage(failed_job.job_id, "s0_ingest").status == "DONE"
    assert state_db.get_stage(failed_job.job_id, "s1_asr_prosody").status == "DONE"
    assert state_db.get_stage(failed_job.job_id, "s2_keyframe_ocr").status == "DONE"
    assert state_db.get_stage(failed_job.job_id, "s3_align_prune").status == "FAILED"

    # Resume with a fresh pipeline instance pointing at the same StateDB and adapters
    resumed_pipeline = DistillationPipeline(
        settings=settings,
        state_db=state_db,
        asr_adapter=mock_asr,
        ocr_adapter=mock_ocr,
        extra_stages=[flaky_s3],
    )
    resumed_result = resumed_pipeline.run(
        video_path,
        source_teacher_id="src_01",
        subject="math_9",
        roi_config=roi_cfg,
    )

    assert resumed_result.job_id == failed_job.job_id
    assert resumed_result.reused_existing_job is True
    assert resumed_result.skipped_stages == ["s0_ingest", "s1_asr_prosody", "s2_keyframe_ocr"]
    assert resumed_result.executed_stages == ["s3_align_prune"]
    assert mock_asr.call_count == asr_calls_after_first_run
    assert mock_ocr.call_count == ocr_calls_after_first_run
    assert state_db.get_job(resumed_result.job_id).status == "DONE"
    assert resumed_result.artifacts["s3_align_prune"]["aligned_keyframes"] == ocr_calls_after_first_run


def test_duplicate_sha256_reuses_job_and_missing_artifact_forces_targeted_rerun(
    tmp_path: Path,
) -> None:
    """Duplicate SHA-256 video reuses job; deleting an artifact file reruns only that stage."""
    video_path = synthesize_lecture_mp4(
        tmp_path / "original.mp4",
        with_audio=True,
        fps=2.0,
        duration_sec=6,
    )
    duplicate_copy_path = tmp_path / "copy_same_bytes.mp4"
    shutil.copy2(video_path, duplicate_copy_path)

    roi_cfg = ROIConfig(
        board_bbox=BoundingBox(x1=0, y1=0, x2=480, y2=320),
        exclude_bboxes=[BoundingBox(x1=340, y1=200, x2=470, y2=310)],
    )
    settings = make_test_settings(tmp_path)
    state_db = StateDB(settings.resolved_checkpoints_db_path, clock=InjectableClock())
    mock_asr = MockASR()
    mock_ocr = MockOCRAdapter()

    pipeline = DistillationPipeline(
        settings=settings,
        state_db=state_db,
        asr_adapter=mock_asr,
        ocr_adapter=mock_ocr,
    )

    first_run = pipeline.run(
        video_path,
        source_teacher_id="src_02",
        subject="math_9",
        roi_config=roi_cfg,
    )
    assert first_run.reused_existing_job is False
    assert first_run.executed_stages == ["s0_ingest", "s1_asr_prosody", "s2_keyframe_ocr"]
    initial_asr_calls = mock_asr.call_count
    initial_ocr_calls = mock_ocr.call_count
    assert initial_asr_calls == 1
    assert initial_ocr_calls >= 1

    # Running on a copied file with identical SHA-256 reuses the job and skips all stages
    dup_run = pipeline.run(
        duplicate_copy_path,
        source_teacher_id="src_02",
        subject="math_9",
        roi_config=roi_cfg,
    )
    assert dup_run.job_id == first_run.job_id
    assert dup_run.reused_existing_job is True
    assert dup_run.executed_stages == []
    assert dup_run.skipped_stages == ["s0_ingest", "s1_asr_prosody", "s2_keyframe_ocr"]
    assert mock_asr.call_count == initial_asr_calls
    assert mock_ocr.call_count == initial_ocr_calls

    # Delete Stage 1 artifact file from disk -> only s1_asr_prosody must rerun!
    s1_checkpoint = state_db.get_stage(first_run.job_id, "s1_asr_prosody")
    assert s1_checkpoint is not None and s1_checkpoint.artifact_path is not None
    Path(s1_checkpoint.artifact_path).unlink()

    rerun_s1 = pipeline.run(
        video_path,
        source_teacher_id="src_02",
        subject="math_9",
        roi_config=roi_cfg,
    )
    assert rerun_s1.executed_stages == ["s1_asr_prosody"]
    assert rerun_s1.skipped_stages == ["s0_ingest", "s2_keyframe_ocr"]
    assert mock_asr.call_count == initial_asr_calls + 1
    assert mock_ocr.call_count == initial_ocr_calls
    assert Path(s1_checkpoint.artifact_path).is_file()

    # Delete one Stage 2 keyframe PNG (auxiliary artifact) -> only s2_keyframe_ocr must rerun!
    s2_checkpoint = state_db.get_stage(first_run.job_id, "s2_keyframe_ocr")
    assert s2_checkpoint is not None and s2_checkpoint.extra_artifacts
    Path(s2_checkpoint.extra_artifacts[0]).unlink()

    rerun_s2 = pipeline.run(
        video_path,
        source_teacher_id="src_02",
        subject="math_9",
        roi_config=roi_cfg,
    )
    assert rerun_s2.executed_stages == ["s2_keyframe_ocr"]
    assert rerun_s2.skipped_stages == ["s0_ingest", "s1_asr_prosody"]
    assert mock_asr.call_count == initial_asr_calls + 1
    assert mock_ocr.call_count == initial_ocr_calls * 2
    assert Path(s2_checkpoint.extra_artifacts[0]).is_file()


def test_atomic_write_json_leaves_no_temp_files(tmp_path: Path) -> None:
    """Verify atomic JSON helper writes complete payload and leaves zero temporary files."""
    target = tmp_path / "nested" / "artifact.json"
    atomic_write_json(target, {"status": "ok", "count": 3})
    assert target.is_file()
    assert json.loads(target.read_text(encoding="utf-8")) == {"status": "ok", "count": 3}
    leftovers = [p for p in target.parent.iterdir() if p.name != "artifact.json"]
    assert leftovers == []


def test_stage_input_change_reruns_affected_and_downstream_skipping_unrelated(
    tmp_path: Path,
) -> None:
    """Regression (doi_roi): changing ROI, ASR config, or chat replay reruns target+downstream only."""
    video_path = synthesize_lecture_mp4(
        tmp_path / "cfg_change.mp4",
        with_audio=True,
        fps=2.0,
        duration_sec=6,
    )
    settings = make_test_settings(tmp_path)
    state_db = StateDB(settings.resolved_checkpoints_db_path, clock=InjectableClock())
    mock_asr = MockASR()
    mock_ocr = MockOCRAdapter()

    def run_once(
        *,
        roi: ROIConfig | None = None,
        chat_path: Path | None = None,
    ) -> Any:
        s3 = SimulatedStage3AlignStage(fail_first=False)
        pipe = DistillationPipeline(
            settings=settings,
            state_db=state_db,
            asr_adapter=mock_asr,
            ocr_adapter=mock_ocr,
            extra_stages=[s3],
        )
        return pipe.run(
            video_path,
            source_teacher_id="src_01",
            subject="physics_12",
            roi_config=roi,
            chat_replay_path=chat_path,
        )

    r1 = run_once(roi=None)
    assert r1.executed_stages == [
        "s0_ingest",
        "s1_asr_prosody",
        "s2_keyframe_ocr",
        "s3_align_prune",
    ]
    asr_after_r1 = mock_asr.call_count
    ocr_after_r1 = mock_ocr.call_count

    # 1) Change ROI only -> s0 & s1 (ASR) must be skipped; s2 & s3 must rerun
    cam_roi = ROIConfig(exclude_bboxes=[BoundingBox(x1=340, y1=200, x2=470, y2=310)])
    r2 = run_once(roi=cam_roi)
    assert r2.skipped_stages == ["s0_ingest", "s1_asr_prosody"]
    assert r2.executed_stages == ["s2_keyframe_ocr", "s3_align_prune"]
    assert mock_asr.call_count == asr_after_r1
    assert mock_ocr.call_count > ocr_after_r1
    ocr_after_r2 = mock_ocr.call_count

    # 2) Change ASR/prosody config only -> s0 & s2 (OCR) must be skipped; s1 & s3 must rerun
    settings.prosody_turn_gap_sec = 1.4
    r3 = run_once(roi=cam_roi)
    assert r3.skipped_stages == ["s0_ingest", "s2_keyframe_ocr"]
    assert r3.executed_stages == ["s1_asr_prosody", "s3_align_prune"]
    assert mock_asr.call_count == asr_after_r1 + 1
    assert mock_ocr.call_count == ocr_after_r2

    # 3) Attach chat replay -> s0 & s3 must rerun; s1 (ASR) & s2 (OCR) must be skipped
    chat_file = tmp_path / "chat.json"
    chat_file.write_text(
        json.dumps([{"timestamp_sec": 1.0, "user_id": "u1", "text": "chon A"}]),
        encoding="utf-8",
    )
    r4 = run_once(roi=cam_roi, chat_path=chat_file)
    assert r4.skipped_stages == ["s1_asr_prosody", "s2_keyframe_ocr"]
    assert r4.executed_stages == ["s0_ingest", "s3_align_prune"]
    assert len(r4.artifacts["s0_ingest"].chat_messages) == 1
    assert mock_asr.call_count == asr_after_r1 + 1
    assert mock_ocr.call_count == ocr_after_r2


def test_truncated_artifact_json_reruns_corrupted_stage_cleanly(tmp_path: Path) -> None:
    """Regression (cat_cut): truncated artifact JSON when stage is DONE must trigger rerun."""
    video_path = synthesize_lecture_mp4(
        tmp_path / "trunc.mp4",
        with_audio=True,
        fps=2.0,
        duration_sec=6,
    )
    cam_roi = ROIConfig(exclude_bboxes=[BoundingBox(x1=340, y1=200, x2=470, y2=310)])
    settings = make_test_settings(tmp_path)
    state_db = StateDB(settings.resolved_checkpoints_db_path, clock=InjectableClock())
    mock_asr = MockASR()
    mock_ocr = MockOCRAdapter()

    pipe = DistillationPipeline(
        settings=settings,
        state_db=state_db,
        asr_adapter=mock_asr,
        ocr_adapter=mock_ocr,
    )
    first = pipe.run(video_path, source_teacher_id="src_01", subject="math_9", roi_config=cam_roi)
    s2_ckpt = state_db.get_stage(first.job_id, "s2_keyframe_ocr")
    assert s2_ckpt is not None and s2_ckpt.artifact_path is not None

    s2_json_path = Path(s2_ckpt.artifact_path)
    s2_json_path.write_text(s2_json_path.read_text(encoding="utf-8")[:40], encoding="utf-8")

    asr_before = mock_asr.call_count
    ocr_before = mock_ocr.call_count
    recovered = pipe.run(
        video_path,
        source_teacher_id="src_01",
        subject="math_9",
        roi_config=cam_roi,
    )
    assert recovered.skipped_stages == ["s0_ingest", "s1_asr_prosody"]
    assert recovered.executed_stages == ["s2_keyframe_ocr"]
    assert mock_asr.call_count == asr_before
    assert mock_ocr.call_count > ocr_before
    assert len(recovered.artifacts["s2_keyframe_ocr"].keyframes) >= 1

