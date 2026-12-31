"""Stage execution abstractions and shared pipeline context."""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel

from distillation.config import DistillationSettings
from distillation.schemas.raw import ROIConfig, VideoJob
from distillation.state_db import StateDB


@dataclass
class PipelineContext:
    """Mutable job execution state shared across sequential pipeline stages."""

    settings: DistillationSettings
    state_db: StateDB
    video_path: Path
    source_teacher_id: str
    subject: str
    roi_config: ROIConfig = field(default_factory=ROIConfig)
    chat_replay_path: Optional[Path] = None
    registered_stage_names: tuple[str, ...] = ()
    job: Optional[VideoJob] = None
    reused_existing_job: bool = False
    artifacts: dict[str, Any] = field(default_factory=dict)

    def require_job(self) -> VideoJob:
        """Return the initialized ``VideoJob`` or raise ``RuntimeError`` if Stage 0 has not run."""
        if self.job is None:
            raise RuntimeError("PipelineContext.job is not initialized; Stage 0 must run first.")
        return self.job

    def stage_artifact_path(self, stage_name: str) -> Path:
        """Return the canonical JSON artifact path for ``stage_name``."""
        job = self.require_job()
        return self.settings.artifacts_dir / job.job_id / f"{stage_name}.json"


@dataclass
class StageExecutionResult:
    """Artifact payload and file paths produced by executing a single stage."""

    artifact: BaseModel | dict[str, Any]
    artifact_path: Path
    extra_artifacts: list[Path] = field(default_factory=list)


def hash_stage_inputs(payload: dict[str, Any]) -> str:
    """Compute a canonical SHA-256 hex fingerprint for stage-affecting inputs."""
    serialized = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


class BasePipelineStage(ABC):
    """Abstract base class for pluggable distillation stages (s0 through s6)."""

    stage_name: str
    # None means this stage depends on ALL preceding stages in the pipeline sequence.
    # Stages with independent branches (e.g. s1_asr_prosody vs s2_keyframe_ocr) set
    # explicit upstream stage names so unrelated changes do not trigger redundant reruns.
    upstream_stages: Optional[tuple[str, ...]] = None

    def compute_input_hash(self, context: PipelineContext) -> str:
        """Return a deterministic hash of inputs/settings that directly affect this stage."""
        job_sha = context.job.video_sha256 if context.job is not None else ""
        return hash_stage_inputs(
            {
                "stage_name": self.stage_name,
                "stage_class": type(self).__qualname__,
                "video_sha256": job_sha,
            }
        )

    @abstractmethod
    def execute(self, context: PipelineContext) -> StageExecutionResult:
        """Execute stage computation and return the artifact payload and file paths."""

    @abstractmethod
    def load_cached(self, artifact_path: Path) -> Any:
        """Deserialize a previously persisted stage artifact when skipping a DONE stage."""
