"""Stage implementations for Lecture Distillation (s0..s6)."""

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
from distillation.stages.s3_align_prune import AlignPruneStage
from distillation.stages.s4_extract_pedagogy import ExtractPedagogyStage
from distillation.stages.s5_verify_sanitize import VerifySanitizeStage
from distillation.stages.s6_index_export import IndexExportStage, export_assets

__all__ = [
    "AlignPruneStage",
    "ExtractPedagogyStage",
    "IndexExportStage",
    "VerifySanitizeStage",
    "export_assets",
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
