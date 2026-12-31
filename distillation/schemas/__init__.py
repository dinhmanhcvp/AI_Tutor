"""Public schema exports for the Lecture Distillation Pipeline."""

from __future__ import annotations

from distillation.schemas.aligned import AlignedChunk, PedagogicalSegment
from distillation.schemas.distilled import (
    FSMStateTag,
    LexiconEntry,
    MathPronunciationEntry,
    MisconceptionNode,
    PacingTelemetry,
    StyleCard,
    Telemetry,
)
from distillation.schemas.raw import (
    ASRStageOutput,
    BoundingBox,
    ChatReplayMessage,
    IngestArtifact,
    KeyframeCandidate,
    KeyframeStageOutput,
    KeyframeState,
    OCRResult,
    ProsodyStats,
    ROIConfig,
    StageStatus,
    TranscriptSegment,
    TranscriptWord,
    VideoJob,
    VideoMetadata,
    validate_source_teacher_id,
)

__all__ = [
    "ASRStageOutput",
    "AlignedChunk",
    "BoundingBox",
    "ChatReplayMessage",
    "FSMStateTag",
    "IngestArtifact",
    "KeyframeCandidate",
    "KeyframeStageOutput",
    "KeyframeState",
    "LexiconEntry",
    "MathPronunciationEntry",
    "MisconceptionNode",
    "OCRResult",
    "PacingTelemetry",
    "PedagogicalSegment",
    "ProsodyStats",
    "ROIConfig",
    "StageStatus",
    "StyleCard",
    "Telemetry",
    "TranscriptSegment",
    "TranscriptWord",
    "VideoJob",
    "VideoMetadata",
    "validate_source_teacher_id",
]
