"""Application configuration backed by Pydantic Settings v2."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class AppSettings(BaseSettings):
    """Centralized configuration for the AI Livestream Tutor backend."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_env: Literal["development", "testing", "production"] = "development"
    stream_mode: Literal["TRAP_HUNT", "EXAM_WALKTHROUGH", "POMODORO_STUDY"] = "TRAP_HUNT"
    mentor_approval_required: bool = False

    # Adapter providers (offline-first defaults)
    chat_provider: Literal["mock", "youtube", "facebook"] = "mock"
    llm_provider: Literal["mock", "gemini", "openai"] = "mock"
    tts_provider: Literal["mock", "edge_tts", "elevenlabs", "vieneu"] = "mock"

    # Timing & Resilience parameters
    poll_duration_sec: int = Field(default=45, ge=10, le=300)
    triage_interval_sec: float = Field(default=2.5, ge=0.5, le=15.0)
    cluster_window_sec: int = Field(default=90, ge=10, le=600)
    sympy_timeout_sec: float = Field(default=2.0, gt=0.2, le=10.0)
    prebuffer_size: int = Field(default=2, ge=1, le=5)
    max_dead_air_ms: int = Field(default=3000, ge=1000, le=10000)

    # Paths
    sqlite_db_path: Path = Field(default=PROJECT_ROOT / "backend" / "data" / "runtime_tutor.sqlite3")
    problem_bank_path: Path = Field(default=PROJECT_ROOT / "backend" / "data" / "problem_bank_sample.json")
    media_tts_dir: Path = Field(default=PROJECT_ROOT / "backend" / "data" / "media" / "tts")
    exports_dir: Path = Field(default=PROJECT_ROOT / "exports")
    distilled_data_dir: Path = Field(default=PROJECT_ROOT / "backend" / "data" / "distilled")

    # External API keys (only required when switching off mock providers)
    youtube_api_key: str = ""
    youtube_broadcast_id: str = ""
    facebook_access_token: str = ""
    facebook_live_video_id: str = ""
    allow_external_upload: bool = False  # Viewer text leaves this machine only when true.
    gemini_api_key: str = ""
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    tutor_llm_model: str = "gemini-3.1-flash-lite"
    openai_api_key: str = ""
    elevenlabs_api_key: str = ""
    edge_tts_voice: str = "vi-VN-NamMinhNeural"

    # VieNeu-TTS runs on this machine in its own Python environment; a relative path starts at the project root.
    vieneu_python: str = ""
    vieneu_voice: str = "Hải Đăng"
    vieneu_precision: Literal["int8", "fp32"] = "int8"

    # Operator access to /studio; an empty token disables remote control.
    studio_token: str = ""


def get_settings() -> AppSettings:
    """Return validated application settings."""
    return AppSettings()
