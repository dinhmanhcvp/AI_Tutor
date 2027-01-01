"""Configuration for the Lecture Distillation Pipeline backed by Pydantic Settings v2."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Literal, Optional

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class DistillationSettings(BaseSettings):
    """Centralized settings for offline multimodal lecture distillation.

    Defaults are tuned for a 4 GB VRAM workstation (e.g. RTX 3050 Ti) while
    allowing full override via environment variables or constructor arguments.
    """

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_mode: Literal["mock", "staging", "production"] = "mock"

    # Workspace & output directories
    workspace_dir: Path = Field(default=PROJECT_ROOT / "distillation" / "workspace")
    checkpoints_db_path: Optional[Path] = None
    distilled_output_dir: Path = Field(default=PROJECT_ROOT / "backend" / "data" / "distilled")

    # Media ingestion & hashing
    ffmpeg_binary: str = Field(default="ffmpeg", min_length=1)
    ffmpeg_timeout_sec: float = Field(default=300.0, gt=1.0, le=7200.0)
    hash_chunk_size_bytes: int = Field(default=1024 * 1024, ge=4096)
    audio_sample_rate: int = Field(default=16000, ge=8000, le=48000)
    audio_channels: int = Field(default=1, ge=1, le=2)

    # Hardware / VRAM hygiene (4 GB VRAM default for local RTX 3050 Ti)
    vram_limit_gb: float = Field(default=4.0, gt=0.5, le=80.0)

    # Stage 1: ASR & Prosody settings
    asr_provider: Literal["mock", "faster_whisper"] = "mock"
    asr_model_size: str = Field(default="small", min_length=1)
    asr_compute_type: str = Field(default="int8_float16", min_length=1)
    asr_device: Literal["auto", "cuda", "cpu"] = "auto"
    asr_language: str = Field(default="vi", min_length=2)
    asr_beam_size: int = Field(default=5, ge=1, le=20)
    asr_vad_filter: bool = True
    prosody_turn_gap_sec: float = Field(default=0.6, gt=0.05, le=10.0)

    # Stage 2: Keyframe detection & Vision OCR settings
    ocr_provider: Literal["mock", "vision_llm"] = "mock"
    vision_ocr_provider: str = "mock"
    vision_ocr_api_key: str = ""
    vision_ocr_model: str = ""
    keyframe_sample_fps: float = Field(default=1.0, gt=0.05, le=30.0)
    keyframe_stability_duration_sec: float = Field(default=1.5, gt=0.0, le=30.0)
    keyframe_change_threshold: float = Field(default=0.006, gt=0.0001, lt=1.0)
    keyframe_stability_threshold: float = Field(default=0.004, gt=0.00005, lt=1.0)

    # Stage 3-6 downstream parameters
    llm_provider: str = "mock"
    llm_api_key: str = ""
    llm_model: str = ""

    # Real providers send board images and speech to a third party: opt in explicitly.
    allow_external_upload: bool = False
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    max_external_calls_per_run: int = Field(default=500, ge=1)
    external_calls_per_minute: int = Field(default=10, ge=1)
    min_distinct_teacher_sources: int = Field(default=3, ge=1)
    forbidden_terms: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def populate_derived_paths(self) -> DistillationSettings:
        if self.checkpoints_db_path is None:
            self.checkpoints_db_path = self.workspace_dir / "checkpoints.db"
        if self.keyframe_stability_threshold > self.keyframe_change_threshold:
            raise ValueError(
                "keyframe_stability_threshold must not exceed keyframe_change_threshold."
            )
        return self

    @property
    def resolved_checkpoints_db_path(self) -> Path:
        """Return the SQLite checkpoint database path."""
        return self.checkpoints_db_path or (self.workspace_dir / "checkpoints.db")

    @property
    def audio_dir(self) -> Path:
        """Directory storing extracted 16 kHz mono PCM16 WAV files."""
        return self.workspace_dir / "audio"

    @property
    def frames_dir(self) -> Path:
        """Directory storing deduplicated stable keyframe PNG images."""
        return self.workspace_dir / "frames"

    @property
    def artifacts_dir(self) -> Path:
        """Directory storing JSON checkpoint artifacts per job and stage."""
        return self.workspace_dir / "artifacts"

    @property
    def quarantine_dir(self) -> Path:
        """Directory storing items rejected by SymPy or de-identification checks."""
        return self.workspace_dir / "quarantine"

    @property
    def review_dir(self) -> Path:
        """Directory storing pending theory queues and human review decisions."""
        return self.workspace_dir / "review"

    def ensure_workspace_dirs(self) -> None:
        """Create workspace subdirectories if they do not exist."""
        for directory in (
            self.workspace_dir,
            self.audio_dir,
            self.frames_dir,
            self.artifacts_dir,
            self.quarantine_dir,
            self.review_dir,
            self.resolved_checkpoints_db_path.parent,
        ):
            directory.mkdir(parents=True, exist_ok=True)


def resolve_ffmpeg_binary(configured: str = "ffmpeg") -> str:
    """Resolve an executable FFmpeg binary path.

    Checks ``configured`` directly and via ``PATH`` first; falls back to
    ``imageio_ffmpeg``'s bundled binary when running inside restricted environments.
    """
    candidate_path = Path(configured)
    if candidate_path.is_file():
        return str(candidate_path)

    found = shutil.which(configured)
    if found:
        return found

    try:
        import imageio_ffmpeg

        bundled = imageio_ffmpeg.get_ffmpeg_exe()
        if bundled and Path(bundled).is_file():
            return bundled
    except Exception:
        bundled = None

    raise FileNotFoundError(
        f"FFmpeg executable '{configured}' was not found in PATH or imageio_ffmpeg."
    )


def get_distillation_settings() -> DistillationSettings:
    """Return validated distillation settings."""
    return DistillationSettings()
