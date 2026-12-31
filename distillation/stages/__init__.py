"""Stage implementations for Lecture Distillation Phase 1."""

from __future__ import annotations

from distillation.stages.base import BasePipelineStage, PipelineContext, StageExecutionResult
from distillation.stages.s0_ingest import (
    CorruptedMediaError,
    IngestError,
    IngestStage,
    MissingAudioStreamError,
    compute_file_sha256,
    extract_wav_and_metadata,
    load_chat_replay,
)
from distillation.stages.s1_asr_prosody import (
    ASRProsodyStage,
    BaseASRAdapter,
    FasterWhisperASRAdapter,
    MockASR,
    build_asr_adapter,
    compute_prosody_stats,
)
from distillation.stages.s2_keyframe_ocr import (
    BaseOCRAdapter,
    DetectedKeyframe,
    KeyframeOCRStage,
    KeyframeStabilityDetector,
    MockOCRAdapter,
    OCRAdapter,
    apply_roi_mask,
    compute_newly_written_latex,
    compute_ssim,
    iter_sampled_video_frames,
)

__all__ = [
    "ASRProsodyStage",
    "BaseASRAdapter",
    "BaseOCRAdapter",
    "BasePipelineStage",
    "CorruptedMediaError",
    "DetectedKeyframe",
    "FasterWhisperASRAdapter",
    "IngestError",
    "IngestStage",
    "KeyframeOCRStage",
    "KeyframeStabilityDetector",
    "MissingAudioStreamError",
    "MockASR",
    "MockOCRAdapter",
    "OCRAdapter",
    "PipelineContext",
    "StageExecutionResult",
    "apply_roi_mask",
    "build_asr_adapter",
    "compute_file_sha256",
    "compute_newly_written_latex",
    "compute_prosody_stats",
    "compute_ssim",
    "extract_wav_and_metadata",
    "iter_sampled_video_frames",
    "load_chat_replay",
]
