"""Pydantic v2 schemas for raw ingestion jobs, ASR transcripts, and board keyframes."""

from __future__ import annotations

import re
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

StageStatus = Literal["PENDING", "DONE", "FAILED"]

SOURCE_TEACHER_ID_RE = re.compile(r"\Asrc_\d{2}\Z")
SHA256_HEX_RE = re.compile(r"\A[0-9a-fA-F]{64}\Z")
BBOX_CSV_RE = re.compile(r"\A\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\Z")


def validate_source_teacher_id(value: str) -> str:
    """Validate that source_teacher_id strictly matches 'src_NN' with no surrounding whitespace/newlines."""
    if not isinstance(value, str) or not SOURCE_TEACHER_ID_RE.fullmatch(value):
        raise ValueError(
            f"source_teacher_id must strictly match anonymized format 'src_NN' (e.g. 'src_01'), got {value!r}."
        )
    return value


def validate_sha256_hex(value: str) -> str:
    """Validate a strict 64-character hexadecimal SHA-256 digest."""
    if not isinstance(value, str) or not SHA256_HEX_RE.fullmatch(value):
        raise ValueError(f"Expected 64-char hex SHA-256 digest, got {value!r}.")
    return value.lower()


def validate_clean_identifier(value: str, field_name: str = "identifier") -> str:
    """Reject empty, whitespace-only, or control-character-containing identifiers."""
    if not isinstance(value, str) or not value or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string.")
    if any(ord(ch) < 32 for ch in value):
        raise ValueError(f"{field_name} must not contain control characters or newlines: {value!r}.")
    return value.strip()


class BoundingBox(BaseModel):
    """Axis-aligned pixel bounding box (x1, y1, x2, y2) with top-left origin."""

    x1: int = Field(ge=0)
    y1: int = Field(ge=0)
    x2: int = Field(gt=0)
    y2: int = Field(gt=0)

    @model_validator(mode="after")
    def check_bounds(self) -> BoundingBox:
        if self.x2 <= self.x1:
            raise ValueError(f"x2 ({self.x2}) must be greater than x1 ({self.x1}).")
        if self.y2 <= self.y1:
            raise ValueError(f"y2 ({self.y2}) must be greater than y1 ({self.y1}).")
        return self

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    @classmethod
    def from_xywh(cls, x: int, y: int, width: int, height: int) -> BoundingBox:
        """Construct a BoundingBox from (x, y, width, height)."""
        return cls(x1=x, y1=y, x2=x + width, y2=y + height)

    @classmethod
    def from_csv(cls, spec: str) -> BoundingBox:
        """Parse 'x1,y1,x2,y2' string representation used by the CLI."""
        match = BBOX_CSV_RE.fullmatch(spec) if isinstance(spec, str) else None
        if match is None:
            raise ValueError(f"Expected 'x1,y1,x2,y2' bounding box string, got {spec!r}.")
        return cls(
            x1=int(match.group(1)),
            y1=int(match.group(2)),
            x2=int(match.group(3)),
            y2=int(match.group(4)),
        )

    def clamp(self, frame_width: int, frame_height: int) -> Optional[BoundingBox]:
        """Clamp box coordinates to frame dimensions; return None if intersection is empty."""
        cx1 = max(0, min(self.x1, frame_width))
        cy1 = max(0, min(self.y1, frame_height))
        cx2 = max(0, min(self.x2, frame_width))
        cy2 = max(0, min(self.y2, frame_height))
        if cx2 <= cx1 or cy2 <= cy1:
            return None
        return BoundingBox(x1=cx1, y1=cy1, x2=cx2, y2=cy2)


class ROIConfig(BaseModel):
    """Board crop region and exclusion regions (webcam, live chat overlay, watermarks)."""

    board_bbox: Optional[BoundingBox] = None
    exclude_bboxes: list[BoundingBox] = Field(default_factory=list)


class VideoMetadata(BaseModel):
    """Technical media metadata extracted during Stage 0 ingestion."""

    duration_sec: float = Field(gt=0.0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    fps: float = Field(gt=0.0)
    frame_count: int = Field(ge=1)
    has_audio: bool = True
    audio_sample_rate_hz: int = Field(default=16000, gt=0)
    audio_channels: int = Field(default=1, ge=1)
    video_codec: Optional[str] = None
    audio_codec: Optional[str] = None
    file_size_bytes: int = Field(gt=0)


class ChatReplayMessage(BaseModel):
    """Single viewer comment from an optional livestream chat replay JSON file."""

    timestamp_sec: float = Field(ge=0.0)
    user_id: str = ""
    text: str = Field(min_length=1)


class VideoJob(BaseModel):
    """Tracked distillation job persisted in SQLite checkpoints database."""

    job_id: str = Field(min_length=1)
    video_path: str = Field(min_length=1)
    video_sha256: str = Field(min_length=64, max_length=64)
    source_teacher_id: str
    subject: str = Field(min_length=1)
    audio_wav_path: Optional[str] = None
    chat_replay_path: Optional[str] = None
    roi_config: ROIConfig = Field(default_factory=ROIConfig)
    metadata: Optional[VideoMetadata] = None
    status: StageStatus = "PENDING"
    error_message: Optional[str] = None
    created_at: str
    updated_at: str

    @field_validator("source_teacher_id")
    @classmethod
    def check_teacher_id(cls, value: str) -> str:
        return validate_source_teacher_id(value)

    @field_validator("video_sha256")
    @classmethod
    def check_video_sha256(cls, value: str) -> str:
        return validate_sha256_hex(value)

    @field_validator("subject")
    @classmethod
    def check_subject(cls, value: str) -> str:
        return validate_clean_identifier(value, "subject")


class IngestArtifact(BaseModel):
    """Serialized Stage 0 output artifact."""

    job_id: str = Field(min_length=1)
    video_path: str = Field(min_length=1)
    video_sha256: str = Field(min_length=64, max_length=64)
    source_teacher_id: str
    subject: str = Field(min_length=1)
    audio_wav_path: str = Field(min_length=1)
    chat_replay_path: Optional[str] = None
    roi_config: ROIConfig = Field(default_factory=ROIConfig)
    metadata: VideoMetadata
    chat_messages: list[ChatReplayMessage] = Field(default_factory=list)
    reused_existing_job: bool = False

    @field_validator("source_teacher_id")
    @classmethod
    def check_teacher_id(cls, value: str) -> str:
        return validate_source_teacher_id(value)

    @field_validator("video_sha256")
    @classmethod
    def check_video_sha256(cls, value: str) -> str:
        return validate_sha256_hex(value)

    @field_validator("subject")
    @classmethod
    def check_subject(cls, value: str) -> str:
        return validate_clean_identifier(value, "subject")


class TranscriptWord(BaseModel):
    """Word-level timestamp entry emitted by ASR."""

    word: str = Field(min_length=1)
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(ge=0.0)
    probability: float = Field(default=1.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_word_span(self) -> TranscriptWord:
        if self.end_sec < self.start_sec:
            raise ValueError("TranscriptWord.end_sec must be >= start_sec.")
        return self


class TranscriptSegment(BaseModel):
    """Utterance segment with word-level timestamps and average log probability."""

    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(ge=0.0)
    text: str
    words: list[TranscriptWord] = Field(default_factory=list)
    avg_logprob: float = 0.0

    @model_validator(mode="after")
    def validate_segment_span(self) -> TranscriptSegment:
        if self.end_sec < self.start_sec:
            raise ValueError("TranscriptSegment.end_sec must be >= start_sec.")
        return self


class ProsodyStats(BaseModel):
    """Prosody and pacing telemetry computed from Stage 1 ASR output."""

    speaking_rate_wpm: float = Field(ge=0.0)
    post_question_pause_sec: float = Field(ge=0.0)
    turn_word_count: float = Field(ge=0.0)
    total_words: int = Field(default=0, ge=0)
    total_speech_duration_sec: float = Field(default=0.0, ge=0.0)
    turn_count: int = Field(default=0, ge=0)
    question_count: int = Field(default=0, ge=0)
    phase_wpm_values: list[float] = Field(default_factory=list)
    turn_word_counts: list[int] = Field(default_factory=list)
    post_question_pauses_sec: list[float] = Field(default_factory=list)


class ASRStageOutput(BaseModel):
    """Serialized Stage 1 output artifact combining segments and prosody metrics."""

    job_id: str = Field(min_length=1)
    audio_wav_path: str = Field(min_length=1)
    segments: list[TranscriptSegment] = Field(default_factory=list)
    prosody: ProsodyStats


class OCRResult(BaseModel):
    """Structured Vision OCR output for a single stable board keyframe."""

    board_latex_lines: list[str] = Field(default_factory=list)
    problem_statement: Optional[str] = None
    has_diagram: bool = False
    annotations: list[str] = Field(default_factory=list)


class KeyframeCandidate(BaseModel):
    """Detected board keyframe that passed both change and temporal stability gates."""

    frame_index: int = Field(ge=0)
    timestamp_sec: float = Field(ge=0.0)
    change_score: float = Field(ge=0.0)
    ssim_to_previous: float = Field(ge=-1.0, le=1.0)
    stability_duration_sec: float = Field(ge=0.0)
    image_path: str = Field(min_length=1)


class KeyframeState(BaseModel):
    """Board visual state at a committed keyframe timestamp after Vision OCR and diffing."""

    keyframe_id: str = Field(min_length=1)
    frame_index: int = Field(ge=0)
    timestamp_sec: float = Field(ge=0.0)
    image_path: str = Field(min_length=1)
    change_score: float = Field(ge=0.0)
    ssim_to_previous: float = Field(default=1.0, ge=-1.0, le=1.0)
    stability_duration_sec: float = Field(ge=0.0)
    board_latex_lines: list[str] = Field(default_factory=list)
    full_board_latex: str = ""
    newly_written_latex: list[str] = Field(default_factory=list)
    problem_statement: Optional[str] = None
    has_diagram: bool = False
    annotations: list[str] = Field(default_factory=list)


class KeyframeStageOutput(BaseModel):
    """Serialized Stage 2 output artifact containing deduplicated board keyframes."""

    job_id: str = Field(min_length=1)
    total_video_frames: int = Field(ge=0)
    total_frames_sampled: int = Field(ge=0)
    keyframes: list[KeyframeState] = Field(default_factory=list)
    reduction_ratio: float = Field(ge=0.0, le=1.0)
