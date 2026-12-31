"""Multimodal Lecture Distillation Pipeline for AI Livestream Tutor."""

from __future__ import annotations

from distillation.config import DistillationSettings, get_distillation_settings
from distillation.pipeline import DistillationPipeline, PipelineRunResult
from distillation.state_db import StateDB

__all__ = [
    "DistillationPipeline",
    "DistillationSettings",
    "PipelineRunResult",
    "StateDB",
    "__version__",
    "get_distillation_settings",
]

__version__ = "0.1.0"
