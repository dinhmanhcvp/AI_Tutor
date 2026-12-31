"""Stage 0: Media ingestion, chunked SHA-256 hashing, FFmpeg 16 kHz WAV extraction, and metadata."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import wave
from pathlib import Path
from typing import Any, Optional

import cv2

from distillation.config import DistillationSettings, resolve_ffmpeg_binary
from distillation.schemas.raw import (
    ChatReplayMessage,
    IngestArtifact,
    ROIConfig,
    VideoMetadata,
    validate_source_teacher_id,
)
from distillation.stages.base import (
    BasePipelineStage,
    PipelineContext,
    StageExecutionResult,
    hash_stage_inputs,
)
from distillation.state_db import DEFAULT_PHASE1_STAGES, StateDB

_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_VIDEO_STREAM_RE = re.compile(r"Stream\s+#\d+:\d+.*?:\s*Video:\s*([A-Za-z0-9_.-]+)")
_AUDIO_STREAM_RE = re.compile(r"Stream\s+#\d+:\d+.*?:\s*Audio:\s*([A-Za-z0-9_.-]+)")


class IngestError(RuntimeError):
    """Base exception raised when Stage 0 ingestion fails."""


class CorruptedMediaError(IngestError):
    """Raised when the input video file is empty, unreadable, or lacks a valid video stream."""


class MissingAudioStreamError(IngestError):
    """Raised when the input video file contains no usable audio stream."""


def compute_file_sha256(file_path: Path | str, *, chunk_size: int = 1024 * 1024) -> str:
    """Compute hex SHA-256 digest of ``file_path`` in streaming chunks without loading into RAM."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    resolved = Path(file_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Video file does not exist: {resolved}")

    hasher = hashlib.sha256()
    with resolved.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def load_chat_replay(chat_replay_path: Path | str) -> list[ChatReplayMessage]:
    """Load and validate an optional livestream chat replay JSON file."""
    resolved = Path(chat_replay_path)
    if not resolved.is_file():
        raise IngestError(f"Chat replay file does not exist: {resolved}")

    try:
        raw_data: Any = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise IngestError(f"Invalid chat replay JSON in '{resolved}': {exc}") from exc

    if isinstance(raw_data, dict):
        items = raw_data.get("messages") or raw_data.get("comments") or []
    elif isinstance(raw_data, list):
        items = raw_data
    else:
        raise IngestError(
            f"Chat replay JSON in '{resolved}' must be a list or object with 'messages'."
        )

    messages: list[ChatReplayMessage] = []
    for idx, entry in enumerate(items):
        if not isinstance(entry, dict):
            raise IngestError(f"Chat replay entry #{idx} must be a JSON object.")
        ts_raw = entry.get("timestamp_sec", entry.get("offset_sec", entry.get("t", 0.0)))
        user_raw = entry.get("user_id", entry.get("author", entry.get("user", "")))
        text_raw = entry.get("text", entry.get("message", entry.get("content", "")))
        text_clean = str(text_raw).strip()
        if not text_clean:
            continue
        messages.append(
            ChatReplayMessage(
                timestamp_sec=float(ts_raw),
                user_id=str(user_raw),
                text=text_clean,
            )
        )

    messages.sort(key=lambda msg: msg.timestamp_sec)
    return messages


def _probe_streams_with_ffmpeg(
    ffmpeg_bin: str,
    video_path: Path,
    timeout_sec: float,
) -> tuple[Optional[str], Optional[str], Optional[float], str]:
    """Inspect container streams via FFmpeg argument list (never ``shell=True``)."""
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-nostdin",
        "-i",
        str(video_path),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=timeout_sec,
    )
    stderr_text = proc.stderr or ""

    video_match = _VIDEO_STREAM_RE.search(stderr_text)
    audio_match = _AUDIO_STREAM_RE.search(stderr_text)
    duration_match = _DURATION_RE.search(stderr_text)

    video_codec = video_match.group(1) if video_match else None
    audio_codec = audio_match.group(1) if audio_match else None
    duration_sec: Optional[float] = None
    if duration_match:
        hours = int(duration_match.group(1))
        minutes = int(duration_match.group(2))
        seconds = float(duration_match.group(3))
        duration_sec = hours * 3600.0 + minutes * 60.0 + seconds

    return video_codec, audio_codec, duration_sec, stderr_text


def _probe_video_dimensions_opencv(video_path: Path) -> tuple[int, int, float, int]:
    """Verify at least one decodable video frame and read geometry via OpenCV."""
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise CorruptedMediaError(f"OpenCV could not open video container: {video_path}")

        ok, first_frame = capture.read()
        if not ok or first_frame is None or first_frame.size == 0:
            raise CorruptedMediaError(
                f"Video '{video_path.name}' contains no decodable video frames."
            )

        height, width = first_frame.shape[:2]
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0.0 or fps > 240.0:
            fps = 25.0
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if frame_count < 1:
            frame_count = 1
        return width, height, fps, frame_count
    finally:
        capture.release()


def extract_wav_and_metadata(
    video_path: Path,
    target_wav_path: Path,
    settings: DistillationSettings,
) -> VideoMetadata:
    """Validate media streams and extract 16 kHz mono PCM16 WAV atomically via FFmpeg."""
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file does not exist: {video_path}")

    file_size_bytes = video_path.stat().st_size
    if file_size_bytes <= 0:
        raise CorruptedMediaError(f"Video file '{video_path.name}' is empty (0 bytes).")

    ffmpeg_bin = resolve_ffmpeg_binary(settings.ffmpeg_binary)
    video_codec, audio_codec, probed_duration_sec, probe_stderr = _probe_streams_with_ffmpeg(
        ffmpeg_bin,
        video_path,
        settings.ffmpeg_timeout_sec,
    )

    if video_codec is None:
        snippet = probe_stderr.strip().splitlines()[-1] if probe_stderr.strip() else "invalid data"
        raise CorruptedMediaError(
            f"Corrupted or unreadable video '{video_path.name}': {snippet}"
        )

    width, height, fps, frame_count = _probe_video_dimensions_opencv(video_path)

    if audio_codec is None:
        raise MissingAudioStreamError(
            f"Video '{video_path.name}' has no audio stream; audio is required for lecture distillation."
        )

    target_wav_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_wav_path = target_wav_path.parent / f".{target_wav_path.stem}.{os.getpid()}.tmp.wav"

    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-nostdin",
        "-y",
        "-i",
        str(video_path),
        "-map",
        "0:a:0",
        "-vn",
        "-ac",
        str(settings.audio_channels),
        "-ar",
        str(settings.audio_sample_rate),
        "-acodec",
        "pcm_s16le",
        "-f",
        "wav",
        str(tmp_wav_path),
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=settings.ffmpeg_timeout_sec,
        )
        if proc.returncode != 0:
            err_lower = (proc.stderr or "").lower()
            err_tail = (
                proc.stderr.strip().splitlines()[-1]
                if (proc.stderr and proc.stderr.strip())
                else f"ffmpeg exited with code {proc.returncode}"
            )
            if "matches no streams" in err_lower or "does not contain any stream" in err_lower:
                raise MissingAudioStreamError(
                    f"Video '{video_path.name}' has no extractable audio stream: {err_tail}"
                )
            raise CorruptedMediaError(
                f"FFmpeg failed extracting audio from '{video_path.name}': {err_tail}"
            )

        if not tmp_wav_path.is_file() or tmp_wav_path.stat().st_size == 0:
            raise CorruptedMediaError(
                f"FFmpeg produced an empty WAV file for '{video_path.name}'."
            )

        with wave.open(str(tmp_wav_path), "rb") as wav_file:
            channels = wav_file.getnchannels()
            sample_width = wav_file.getsampwidth()
            sample_rate = wav_file.getframerate()
            num_frames = wav_file.getnframes()

        if channels != settings.audio_channels or sample_width != 2 or sample_rate != settings.audio_sample_rate:
            raise CorruptedMediaError(
                f"Extracted WAV format mismatch: got {sample_rate}Hz, {channels}ch, {sample_width * 8}-bit."
            )
        if num_frames <= 0:
            raise MissingAudioStreamError(
                f"Video '{video_path.name}' audio stream decoded to 0 PCM samples."
            )

        audio_duration_sec = num_frames / float(sample_rate)
        os.replace(tmp_wav_path, target_wav_path)
    except Exception:
        tmp_wav_path.unlink(missing_ok=True)
        raise

    video_duration_est = frame_count / fps if fps > 0 else 0.0
    final_duration_sec = max(
        probed_duration_sec or 0.0,
        audio_duration_sec,
        video_duration_est,
    )

    return VideoMetadata(
        duration_sec=round(final_duration_sec, 4),
        width=width,
        height=height,
        fps=round(fps, 4),
        frame_count=frame_count,
        has_audio=True,
        audio_sample_rate_hz=settings.audio_sample_rate,
        audio_channels=settings.audio_channels,
        video_codec=video_codec,
        audio_codec=audio_codec,
        file_size_bytes=file_size_bytes,
    )


class IngestStage(BasePipelineStage):
    """Stage 0 implementation: deduplicate job by SHA-256, extract WAV, and probe metadata."""

    stage_name = "s0_ingest"
    upstream_stages = ()

    def __init__(self, settings: Optional[DistillationSettings] = None) -> None:
        self._settings = settings

    def compute_input_hash(self, context: PipelineContext) -> str:
        """Fingerprint media extraction settings, metadata tags, and optional chat replay file."""
        job = context.require_job()
        chat_sig: Optional[str] = None
        if context.chat_replay_path is not None:
            if context.chat_replay_path.is_file():
                chat_sig = compute_file_sha256(context.chat_replay_path, chunk_size=65536)
            else:
                chat_sig = f"missing:{context.chat_replay_path}"

        return hash_stage_inputs(
            {
                "stage": self.stage_name,
                "video_sha256": job.video_sha256,
                "source_teacher_id": context.source_teacher_id,
                "subject": context.subject,
                "audio_sample_rate": context.settings.audio_sample_rate,
                "audio_channels": context.settings.audio_channels,
                "chat_replay_sig": chat_sig,
            }
        )

    def load_cached(self, artifact_path: Path) -> IngestArtifact:
        """Load cached ``IngestArtifact`` from JSON and verify WAV readability."""
        cached = IngestArtifact.model_validate_json(artifact_path.read_text(encoding="utf-8"))
        wav_path = Path(cached.audio_wav_path)
        with wave.open(str(wav_path), "rb") as wf:
            if wf.getnframes() <= 0:
                raise ValueError(f"Cached WAV has 0 frames: {wav_path}")
        return cached

    def initialize_context_job(self, context: PipelineContext) -> None:
        """Validate teacher ID, hash video in chunks, and create or reuse the SQLite job."""
        validated_teacher_id = validate_source_teacher_id(context.source_teacher_id)
        context.source_teacher_id = validated_teacher_id
        context.settings.ensure_workspace_dirs()

        video_sha256 = compute_file_sha256(
            context.video_path,
            chunk_size=context.settings.hash_chunk_size_bytes,
        )
        stage_names = context.registered_stage_names or DEFAULT_PHASE1_STAGES
        job, reused = context.state_db.get_or_create_job(
            video_sha256=video_sha256,
            video_path=context.video_path,
            source_teacher_id=validated_teacher_id,
            subject=context.subject,
            roi_config=context.roi_config,
            chat_replay_path=context.chat_replay_path,
            stage_names=stage_names,
        )
        context.job = job
        context.reused_existing_job = reused

    def execute(self, context: PipelineContext) -> StageExecutionResult:
        """Run Stage 0 media validation, WAV extraction, and optional chat replay parsing."""
        if context.job is None:
            self.initialize_context_job(context)
        job = context.require_job()

        target_wav_path = context.settings.audio_dir / f"{job.job_id}.wav"
        metadata = extract_wav_and_metadata(
            context.video_path,
            target_wav_path,
            context.settings,
        )

        chat_messages: list[ChatReplayMessage] = []
        if context.chat_replay_path is not None:
            chat_messages = load_chat_replay(context.chat_replay_path)

        updated_job = context.state_db.update_job_media(
            job.job_id,
            audio_wav_path=target_wav_path,
            metadata=metadata,
        )
        context.job = updated_job

        artifact = IngestArtifact(
            job_id=job.job_id,
            video_path=str(context.video_path.resolve()),
            video_sha256=job.video_sha256,
            source_teacher_id=job.source_teacher_id,
            subject=job.subject,
            audio_wav_path=str(target_wav_path.resolve()),
            chat_replay_path=(
                str(context.chat_replay_path.resolve())
                if context.chat_replay_path is not None
                else None
            ),
            roi_config=context.roi_config,
            metadata=metadata,
            chat_messages=chat_messages,
            reused_existing_job=context.reused_existing_job,
        )
        artifact_path = context.stage_artifact_path(self.stage_name)
        return StageExecutionResult(
            artifact=artifact,
            artifact_path=artifact_path,
            extra_artifacts=[target_wav_path],
        )

    def run(
        self,
        *,
        video_path: Path | str,
        source_teacher_id: str,
        subject: str,
        state_db: StateDB,
        settings: Optional[DistillationSettings] = None,
        roi_config: Optional[ROIConfig] = None,
        chat_replay_path: Optional[Path | str] = None,
    ) -> IngestArtifact:
        """Convenience standalone runner for Stage 0 with checkpoint awareness and failure tracking."""
        effective_settings = settings or self._settings or DistillationSettings()
        ctx = PipelineContext(
            settings=effective_settings,
            state_db=state_db,
            video_path=Path(video_path),
            source_teacher_id=source_teacher_id,
            subject=subject,
            roi_config=roi_config or ROIConfig(),
            chat_replay_path=Path(chat_replay_path) if chat_replay_path is not None else None,
        )
        self.initialize_context_job(ctx)
        job = ctx.require_job()
        input_hash = self.compute_input_hash(ctx)

        if state_db.can_skip_stage(job.job_id, self.stage_name, expected_input_hash=input_hash):
            checkpoint = state_db.get_stage(job.job_id, self.stage_name)
            if checkpoint is not None and checkpoint.artifact_path is not None:
                try:
                    cached = self.load_cached(Path(checkpoint.artifact_path))
                    return cached.model_copy(
                        update={
                            "roi_config": ctx.roi_config,
                            "reused_existing_job": ctx.reused_existing_job,
                        }
                    )
                except Exception:
                    state_db.mark_stage_pending(job.job_id, self.stage_name)

        try:
            result = self.execute(ctx)
            state_db.save_stage_done(
                job.job_id,
                self.stage_name,
                result.artifact_path,
                result.artifact,
                extra_artifacts=result.extra_artifacts,
                input_hash=input_hash,
            )
            assert isinstance(result.artifact, IngestArtifact)
            return result.artifact
        except Exception as exc:
            state_db.mark_stage_failed(job.job_id, self.stage_name, str(exc))
            raise
