"""Tests for Stage 0 ingestion, Stage 1 ASR & prosody metrics, 4GB VRAM config, and schemas."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from distillation.config import DistillationSettings, resolve_ffmpeg_binary
from distillation.pipeline import DistillationPipeline
from distillation.schemas import (
    AlignedChunk,
    MathPronunciationEntry,
    MisconceptionNode,
    PacingTelemetry,
    PedagogicalSegment,
    StyleCard,
    TranscriptSegment,
)
from distillation.stages.s0_ingest import (
    CorruptedMediaError,
    IngestStage,
    MissingAudioStreamError,
    compute_file_sha256,
)
from distillation.stages.s1_asr_prosody import (
    FasterWhisperASRAdapter,
    MockASR,
    compute_prosody_stats,
)
from distillation.state_db import StateDB
from distillation.tests.conftest import make_test_settings, synthesize_lecture_mp4


def test_ingest_valid_video_extracts_16khz_mono_pcm16_wav_and_chat_replay(
    tmp_path: Path,
) -> None:
    """Stage 0 hashes in chunks, extracts 16 kHz mono PCM16 WAV, and loads optional chat replay."""
    video_path = synthesize_lecture_mp4(
        tmp_path / "valid_lecture.mp4",
        with_audio=True,
        fps=4.0,
        duration_sec=3,
    )
    chat_path = tmp_path / "chat_replay.json"
    chat_path.write_text(
        json.dumps(
            [
                {"timestamp_sec": 2.4, "user_id": "hs_2", "text": "em chon B"},
                {"timestamp_sec": 0.8, "user_id": "hs_1", "text": "thay oi dieu kien x >= 2 a?"},
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    expected_sha = hashlib.sha256(video_path.read_bytes()).hexdigest()
    assert compute_file_sha256(video_path, chunk_size=4096) == expected_sha

    settings = make_test_settings(tmp_path)
    state_db = StateDB(settings.resolved_checkpoints_db_path)
    stage0 = IngestStage(settings=settings)

    artifact = stage0.run(
        video_path=video_path,
        source_teacher_id="src_09",
        subject="math_9",
        state_db=state_db,
        settings=settings,
        chat_replay_path=chat_path,
    )

    assert artifact.video_sha256 == expected_sha
    assert artifact.source_teacher_id == "src_09"
    assert artifact.metadata.width == 480
    assert artifact.metadata.height == 320
    assert artifact.metadata.has_audio is True
    assert [m.user_id for m in artifact.chat_messages] == ["hs_1", "hs_2"]

    wav_path = Path(artifact.audio_wav_path)
    assert wav_path.is_file()
    with wave.open(str(wav_path), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 16000
        assert wf.getnframes() > 16000


@pytest.mark.parametrize(
    "bad_teacher_id",
    [
        "teacher_01",
        "src_1",
        "src_123",
        "src_001a",
        "src_01\n",
        "src_01\r\n",
        " src_01",
        "src_01 ",
        "SRC_01",
        "thay_nguyen_a",
        "",
    ],
)
def test_source_teacher_id_enforces_src_nn_format(tmp_path: Path, bad_teacher_id: str) -> None:
    """Reject non-anonymized, trailing-newline, or malformed teacher IDs outside strict 'src_NN'."""
    video_path = tmp_path / "dummy.mp4"
    video_path.write_bytes(b"placeholder")
    settings = make_test_settings(tmp_path)
    state_db = StateDB(settings.resolved_checkpoints_db_path)
    stage0 = IngestStage(settings=settings)

    with pytest.raises(ValueError, match="src_NN"):
        stage0.run(
            video_path=video_path,
            source_teacher_id=bad_teacher_id,
            subject="math_9",
            state_db=state_db,
            settings=settings,
        )


def test_identifiers_and_sha256_reject_trailing_newlines(tmp_path: Path) -> None:
    """Regression (ten_that): audit other validators against trailing newline bypass."""
    settings = make_test_settings(tmp_path)
    state_db = StateDB(settings.resolved_checkpoints_db_path)
    valid_sha = "a" * 64

    with pytest.raises(ValueError, match="SHA-256"):
        state_db.get_or_create_job(
            video_sha256=valid_sha + "\n",
            video_path=tmp_path / "v.mp4",
            source_teacher_id="src_01",
            subject="math_9",
        )

    with pytest.raises(ValueError, match="control characters"):
        state_db.get_or_create_job(
            video_sha256=valid_sha,
            video_path=tmp_path / "v.mp4",
            source_teacher_id="src_01",
            subject="math_9\n",
        )


def test_ingest_video_without_audio_marks_failed_and_raises_clear_error(tmp_path: Path) -> None:
    """Silent video without audio track must raise MissingAudioStreamError and mark job FAILED."""
    silent_video = synthesize_lecture_mp4(
        tmp_path / "silent.mp4",
        with_audio=False,
        fps=2.0,
        duration_sec=3,
    )
    settings = make_test_settings(tmp_path)
    state_db = StateDB(settings.resolved_checkpoints_db_path)
    pipeline = DistillationPipeline(settings=settings, state_db=state_db)

    with pytest.raises(MissingAudioStreamError, match="no audio stream"):
        pipeline.run(
            silent_video,
            source_teacher_id="src_03",
            subject="physics_10",
        )

    jobs = state_db.list_jobs()
    assert len(jobs) == 1
    assert jobs[0].status == "FAILED"
    s0_state = state_db.get_stage(jobs[0].job_id, "s0_ingest")
    assert s0_state is not None
    assert s0_state.status == "FAILED"
    assert "no audio stream" in (s0_state.error_message or "").lower()


def test_ingest_corrupted_video_marks_failed_and_raises_clear_error(tmp_path: Path) -> None:
    """Corrupted/unreadable video bytes must raise CorruptedMediaError and mark job FAILED."""
    corrupted_video = tmp_path / "corrupted.mp4"
    corrupted_video.write_bytes(b"NOT_A_VALID_MP4_HEADER_1234567890")

    settings = make_test_settings(tmp_path)
    state_db = StateDB(settings.resolved_checkpoints_db_path)
    pipeline = DistillationPipeline(settings=settings, state_db=state_db)

    with pytest.raises(CorruptedMediaError, match="Corrupted or unreadable video"):
        pipeline.run(
            corrupted_video,
            source_teacher_id="src_04",
            subject="math_9",
        )

    jobs = state_db.list_jobs()
    assert len(jobs) == 1
    assert jobs[0].status == "FAILED"
    s0_state = state_db.get_stage(jobs[0].job_id, "s0_ingest")
    assert s0_state is not None
    assert s0_state.status == "FAILED"


def test_prosody_metrics_wpm_question_pause_and_turn_words() -> None:
    """Verify exact WPM, post-question pause (ignoring math 'bằng không'), and words per turn."""
    segments = [
        # Turn 1: 10 words over 4.0s (note 'bằng không' is declarative, NOT a question!)
        TranscriptSegment(
            start_sec=0.0,
            end_sec=4.0,
            text="Ta giải phương trình ích bình trừ năm ích bằng không.",
        ),
        # Turn 2 (gap 1.0s >= 0.6s): 6 words over 2.0s, ends with '?'
        TranscriptSegment(
            start_sec=5.0,
            end_sec=7.0,
            text="Nghiệm thứ nhất bằng bao nhiêu?",
        ),
        # Turn 3 (post-question pause = 9.5 - 7.0 = 2.5s): 8 words over 4.0s
        TranscriptSegment(
            start_sec=9.5,
            end_sec=13.5,
            text="Đúng rồi nghiệm thứ nhất là ích bằng không.",
        ),
    ]
    # Word counts:
    # Seg 1: 11 words ("Ta", "giải", "phương", "trình", "ích", "bình", "trừ", "năm", "ích", "bằng", "không.")
    # Seg 2: 6 words ("Nghiệm", "thứ", "nhất", "bằng", "bao", "nhiều?")
    # Seg 3: 9 words ("Đúng", "rồi", "nghiệm", "thứ", "nhất", "là", "ích", "bằng", "không.")
    # Total = 26 words over 10.0s active speech -> 26 / 10 * 60 = 156.0 WPM
    stats = compute_prosody_stats(segments, turn_gap_sec=0.6)

    assert stats.total_words == 26
    assert stats.total_speech_duration_sec == 10.0
    assert stats.speaking_rate_wpm == 156.0
    assert stats.question_count == 1
    assert stats.post_question_pause_sec == 2.5
    assert stats.turn_count == 3
    assert stats.turn_word_counts == [11, 6, 9]
    assert stats.turn_word_count == pytest.approx(26 / 3.0, rel=1e-3)


def _write_wav(path: Path, samples: list[int], *, rate: int = 16000, channels: int = 1) -> Path:
    import struct

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return path


def test_faster_whisper_adapter_passes_float32_array_not_path(tmp_path: Path) -> None:
    import numpy as np

    samples = [0, 16384, -16384, 32767, -32768, 8192]
    wav = _write_wav(tmp_path / "a.wav", samples)
    received: dict[str, Any] = {}

    class FakeModel:
        def transcribe(self, audio: Any, **kwargs: Any) -> tuple[Any, Any]:
            received["audio"] = audio
            received["kwargs"] = kwargs
            return iter([]), SimpleNamespace(language="vi")

    adapter = FasterWhisperASRAdapter(
        model_factory=lambda *a, **k: FakeModel(), cuda_cache_clearer=lambda: None
    )
    assert adapter.transcribe(wav) == []
    assert received["kwargs"]["condition_on_previous_text"] is False
    audio = received["audio"]
    assert isinstance(audio, np.ndarray)
    assert audio.dtype == np.float32
    assert audio.shape == (len(samples),)
    expected = np.array(samples, dtype=np.float32) / 32768.0
    assert np.allclose(audio, expected)
    assert float(audio.min()) >= -1.0 and float(audio.max()) < 1.0


@pytest.mark.parametrize(
    ("rate", "channels", "needle"),
    [(44100, 1, "44100 Hz"), (16000, 2, "2 channel")],
)
def test_faster_whisper_adapter_rejects_wrong_wav_format(
    tmp_path: Path, rate: int, channels: int, needle: str
) -> None:
    wav = _write_wav(tmp_path / "b.wav", [0, 1, 2, 3], rate=rate, channels=channels)
    loaded: list[int] = []
    adapter = FasterWhisperASRAdapter(
        model_factory=lambda *a, **k: loaded.append(1), cuda_cache_clearer=lambda: None
    )
    with pytest.raises(ValueError, match="expected PCM 16-bit mono 16000 Hz") as exc:
        adapter.transcribe(wav)
    assert needle in str(exc.value)
    assert loaded == []


def test_faster_whisper_adapter_configurable_for_4gb_vram_and_releases_on_error(
    tmp_path: Path,
) -> None:
    """Verify configurable model/compute_type and guaranteed VRAM cleanup without downloading weights."""
    custom_settings = DistillationSettings(
        workspace_dir=tmp_path / "ws",
        vram_limit_gb=4.0,
        asr_provider="faster_whisper",
        asr_model_size="tiny",
        asr_compute_type="int8",
        asr_device="cpu",
    )
    assert custom_settings.vram_limit_gb == 4.0
    assert custom_settings.asr_model_size == "tiny"
    assert custom_settings.asr_compute_type == "int8"

    fake_wav = _write_wav(tmp_path / "audio.wav", [0, 100, -100, 200])

    events: list[str] = []

    class FakeModelSuccess:
        def transcribe(self, path: Any, **kwargs: Any) -> tuple[Any, Any]:
            _ = (path, kwargs)
            events.append("transcribe")
            word = SimpleNamespace(word="ích", start=0.0, end=0.5, probability=0.95)
            seg = SimpleNamespace(start=0.0, end=1.0, text=" ích ", words=[word], avg_logprob=-0.1)
            return iter([seg]), SimpleNamespace(language="vi")

        def close(self) -> None:
            events.append("model_closed")

    captured_init: dict[str, Any] = {}

    def success_factory(model_size: str, *, device: str, compute_type: str) -> FakeModelSuccess:
        captured_init.update(model_size=model_size, device=device, compute_type=compute_type)
        events.append("model_loaded")
        return FakeModelSuccess()

    adapter_ok = FasterWhisperASRAdapter(
        model_size=custom_settings.asr_model_size,
        compute_type=custom_settings.asr_compute_type,
        device=custom_settings.asr_device,
        model_factory=success_factory,
        cuda_cache_clearer=lambda: events.append("cuda_cache_cleared"),
    )
    out_segments = adapter_ok.transcribe(fake_wav)
    assert len(out_segments) == 1
    assert out_segments[0].text == "ích"
    assert captured_init == {"model_size": "tiny", "device": "cpu", "compute_type": "int8"}
    assert adapter_ok.cleanup_count == 1
    assert events == ["model_loaded", "transcribe", "model_closed", "cuda_cache_cleared"]

    # Now simulate mid-stream CUDA OOM failure -> model close + VRAM cache clear MUST still run!
    err_events: list[str] = []

    class FakeModelOOM:
        def transcribe(self, path: Any, **kwargs: Any) -> tuple[Any, Any]:
            _ = (path, kwargs)

            def failing_generator() -> Any:
                err_events.append("generator_started")
                raise RuntimeError("CUDA out of memory on 4GB GPU")
                yield  # pragma: no cover

            return failing_generator(), SimpleNamespace(language="vi")

        def close(self) -> None:
            err_events.append("model_closed_on_error")

    adapter_fail = FasterWhisperASRAdapter(
        model_size="medium",
        compute_type="int8_float16",
        device="cuda",
        model_factory=lambda *args, **kwargs: FakeModelOOM(),
        cuda_cache_clearer=lambda: err_events.append("cuda_cache_cleared_on_error"),
    )
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        adapter_fail.transcribe(fake_wav)

    assert adapter_fail.cleanup_count == 1
    assert err_events == [
        "generator_started",
        "model_closed_on_error",
        "cuda_cache_cleared_on_error",
    ]


def test_distilled_and_aligned_schemas_match_spec_section_3(tmp_path: Path) -> None:
    """Validate all Spec Section 3 schemas, aligned schemas, and MockASR standalone execution."""
    card = StyleCard(
        card_id="sc_01",
        fsm_state="TRAP_WARNING",
        subject="math_9",
        topic_tag="phuong_trinh_can",
        trigger_situation="Hon 40% hoc sinh quen dieu kien vế phải khong am",
        pedagogical_move="Kich hoat canh bao bay truoc khi binh phuong hai ve",
        rewritten_templates=["Khoan bình phương vội nhé, kiểm tra dấu vế phải trước!"],
        max_words_recommended=24,
        tone_tags=["tao_kich_tinh", "ngan_gon"],
        source_count=3,
    )
    node = MisconceptionNode(
        node_id="mc_01",
        subject="math_9",
        topic_tag="phuong_trinh_can",
        prerequisite_concepts=["dieu_kien_xac_dinh"],
        trap_name="Binh phuong 2 ve quen dieu kien khong am",
        student_symptom_patterns=["em ra 2 nghiem x=1 va x=5"],
        root_cause="Binh phuong phep bien doi he qua thay vi tuong duong",
        intuitive_remediation="Can bac hai luon khong am nen ve phai x-2 phai >= 0.",
        verified_counterexample_latex=r"\sqrt{2(1)-1} = 1 \ne 1 - 2 = -1",
        sympy_verified=True,
        observed_frequency=5,
    )
    lex = MathPronunciationEntry(
        latex_pattern=r"\Delta'",
        spoken_vi="đen ta phẩy",
        domain="math",
        example_context=r"\Delta' = b'^2 - ac",
        frequency=4,
        approved=True,
    )
    telemetry = PacingTelemetry(
        total_videos_processed=2,
        total_clean_teaching_minutes=45.5,
        recommended_wpm_range=(140, 175),
        avg_words_per_turn_by_state={"TRAP_WARNING": 22, "STEP_EXPLANATION": 35},
        avg_pause_after_question_sec=2.1,
    )
    chunk = AlignedChunk(
        chunk_id="chk_01",
        job_id="job_01",
        keyframe_id="kf_0001",
        window_start_sec=0.0,
        window_end_sec=8.0,
        keyframe_timestamp_sec=2.0,
        full_board_latex=r"\sqrt{2x-1} = x-2",
        newly_written_latex=[r"\sqrt{2x-1} = x-2"],
        raw_spoken_text="Bình phương hai vế nhớ điều kiện cái này",
        resolved_text=r"Bình phương hai vế nhớ điều kiện $x - 2 \ge 0$",
    )
    ped_seg = PedagogicalSegment(
        segment_id="seg_01",
        chunk_id=chunk.chunk_id,
        job_id="job_01",
        source_teacher_id="src_01",
        subject="math_9",
        topic_tag="phuong_trinh_can",
        fsm_state="STEP_EXPLANATION",
        start_sec=0.0,
        end_sec=8.0,
        raw_spoken_text=chunk.raw_spoken_text,
        resolved_text=chunk.resolved_text,
    )

    assert card.max_words_recommended == 24
    assert node.sympy_verified is True
    assert lex.approved is True
    assert telemetry.recommended_wpm_range == (140, 175)
    assert ped_seg.source_teacher_id == "src_01"

    # Verify default MockASR produces timestamped Vietnamese segments on real WAV
    video_path = synthesize_lecture_mp4(tmp_path / "asr_check.mp4", duration_sec=4, fps=2.0)
    settings = make_test_settings(tmp_path)
    state_db = StateDB(settings.resolved_checkpoints_db_path)
    ingest = IngestStage(settings=settings).run(
        video_path=video_path,
        source_teacher_id="src_05",
        subject="math_9",
        state_db=state_db,
        settings=settings,
    )
    mock_asr = MockASR()
    segs = mock_asr.transcribe(Path(ingest.audio_wav_path))
    assert len(segs) >= 2
    assert all(seg.words for seg in segs)


def test_ingest_and_pipeline_work_when_machine_has_no_ffprobe_only_ffmpeg(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Stage 0 and pipeline succeed when ffprobe is completely absent (only ffmpeg exists)."""
    valid_video = synthesize_lecture_mp4(
        tmp_path / "no_ffprobe_valid.mp4",
        with_audio=True,
        fps=2.0,
        duration_sec=4,
    )
    silent_video = synthesize_lecture_mp4(
        tmp_path / "no_ffprobe_silent.mp4",
        with_audio=False,
        fps=2.0,
        duration_sec=3,
    )
    real_ffmpeg = resolve_ffmpeg_binary()

    real_which = shutil.which

    def which_without_ffprobe(cmd: str, mode: int = 1, path: str | None = None) -> str | None:
        if "ffprobe" in Path(cmd).name.lower():
            return None
        return real_which(cmd, mode=mode, path=path)

    real_subprocess_run = subprocess.run
    invoked_binaries: list[str] = []

    def guarded_subprocess_run(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[Any]:
        assert kwargs.get("shell", False) is False
        cmd_arg = args[0] if args else kwargs.get("args")
        assert isinstance(cmd_arg, list) and cmd_arg
        exe_name = Path(str(cmd_arg[0])).name.lower()
        if "ffprobe" in exe_name:
            raise FileNotFoundError("ffprobe is not installed on this machine")
        invoked_binaries.append(exe_name)
        return real_subprocess_run(*args, **kwargs)

    monkeypatch.setattr(shutil, "which", which_without_ffprobe)
    monkeypatch.setattr(subprocess, "run", guarded_subprocess_run)

    assert shutil.which("ffprobe") is None

    settings = make_test_settings(tmp_path)
    settings.ffmpeg_binary = real_ffmpeg
    state_db = StateDB(settings.resolved_checkpoints_db_path)
    pipeline = DistillationPipeline(settings=settings, state_db=state_db)

    result = pipeline.run(
        valid_video,
        source_teacher_id="src_11",
        subject="physics_12",
    )
    assert result.job.status == "DONE"
    ingest_art = result.artifacts["s0_ingest"]
    assert ingest_art.metadata.width == 480
    assert ingest_art.metadata.height == 320
    assert ingest_art.metadata.duration_sec >= 3.5
    assert ingest_art.metadata.has_audio is True
    assert Path(ingest_art.audio_wav_path).is_file()
    assert invoked_binaries
    assert all("ffmpeg" in name and "ffprobe" not in name for name in invoked_binaries)

    with pytest.raises(MissingAudioStreamError, match="no audio stream"):
        pipeline.run(
            silent_video,
            source_teacher_id="src_12",
            subject="physics_12",
        )

