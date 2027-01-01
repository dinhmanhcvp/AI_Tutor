"""Checkpoint-resumable pipeline runner and the factory for the full s0..s6 pipeline."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from distillation.adapters.llm import ExternalUsage, GeminiClient, MockLLMAdapter, build_llm_adapter
from distillation.adapters.ocr import BaseOCRAdapter, MockOCRAdapter, VisionLLMOCRAdapter
from distillation.config import DistillationSettings
from distillation.schemas.raw import IngestArtifact, ROIConfig, VideoJob
from distillation.stages.base import BasePipelineStage, PipelineContext
from distillation.stages.s0_ingest import IngestStage
from distillation.stages.s1_asr_prosody import ASRProsodyStage, BaseASRAdapter, MockASR, build_asr_adapter
from distillation.stages.s2_keyframe_ocr import KeyframeOCRStage
from distillation.stages.s3_align_prune import AlignPruneStage
from distillation.stages.s4_extract_pedagogy import ExtractPedagogyStage
from distillation.stages.s5_verify_sanitize import VerifySanitizeStage
from distillation.stages.s6_index_export import IndexExportStage
from distillation.state_db import StateDB, atomic_write_text

# Sidecar next to the s5 artifact: which forbidden_terms it was sanitized with.
TERMS_FILE = "s5_terms.sha256"
# Sidecar listing the mock providers a finished job used ("[]" means all real).
MOCK_FILE = "mock_providers.json"


def terms_fingerprint(settings: DistillationSettings) -> str:
    return hashlib.sha256("\n".join(sorted(settings.forbidden_terms)).encode("utf-8")).hexdigest()


def build_ocr_adapter(settings: DistillationSettings) -> Optional[BaseOCRAdapter]:
    """``None`` lets Stage 2 use its offline mock."""
    if settings.ocr_provider == "mock":
        return None
    return VisionLLMOCRAdapter(
        GeminiClient(
            api_key=settings.vision_ocr_api_key,
            model=settings.vision_ocr_model,
            base_url=settings.gemini_base_url,
            allow_external_upload=settings.allow_external_upload,
        )
    )


@dataclass
class PipelineRunResult:
    """Summary and artifacts produced by executing ``DistillationPipeline.run``."""

    job: VideoJob
    job_id: str
    reused_existing_job: bool
    executed_stages: list[str] = field(default_factory=list)
    skipped_stages: list[str] = field(default_factory=list)
    artifacts: dict[str, Any] = field(default_factory=dict)


class DistillationPipeline:
    """Sequential checkpoint-resumable runner for Lecture Distillation stages.

    By default wires Stage 0 (``s0_ingest``), Stage 1 (``s1_asr_prosody``), and
    Stage 2 (``s2_keyframe_ocr``), while allowing Phases 2 and 3 to inject Stages
    ``s3`` through ``s6`` via ``extra_stages``, ``stages``, or ``register_stage``.
    """

    def __init__(
        self,
        *,
        settings: Optional[DistillationSettings] = None,
        state_db: Optional[StateDB] = None,
        asr_adapter: Optional[BaseASRAdapter] = None,
        ocr_adapter: Optional[BaseOCRAdapter] = None,
        extra_stages: Optional[Sequence[BasePipelineStage]] = None,
        stages: Optional[Sequence[BasePipelineStage]] = None,
    ) -> None:
        self.settings = settings or DistillationSettings()
        self.settings.ensure_workspace_dirs()
        self.state_db = state_db or StateDB(self.settings.resolved_checkpoints_db_path)

        if stages is not None:
            initial_stages = list(stages)
        else:
            initial_stages = [
                IngestStage(settings=self.settings),
                ASRProsodyStage(asr_adapter=asr_adapter, settings=self.settings),
                KeyframeOCRStage(ocr_adapter=ocr_adapter, settings=self.settings),
            ]
            if extra_stages:
                initial_stages.extend(extra_stages)

        if not initial_stages:
            raise ValueError("DistillationPipeline requires at least one stage.")

        self._stages: list[BasePipelineStage] = []
        for stage in initial_stages:
            self.register_stage(stage)

        self.usage = ExternalUsage(
            max_calls=self.settings.max_external_calls_per_run,
            calls_per_minute=self.settings.external_calls_per_minute,
        )
        self.mock_providers = {
            name for name in ("asr", "ocr", "llm") if getattr(self.settings, f"{name}_provider") == "mock"
        }
        # Extra input-hash material for stages whose own hash does not cover the model.
        self.hash_salts: dict[str, str] = {}

    @property
    def stage_names(self) -> tuple[str, ...]:
        """Ordered tuple of registered stage identifiers."""
        return tuple(stage.stage_name for stage in self._stages)

    def register_stage(self, stage: BasePipelineStage) -> None:
        """Append a downstream stage (e.g., ``s3_align_prune``..``s6_index_export``)."""
        if not getattr(stage, "stage_name", "").strip():
            raise ValueError(f"Stage {stage!r} must define a non-empty stage_name.")
        if any(existing.stage_name == stage.stage_name for existing in self._stages):
            raise ValueError(f"Duplicate stage_name registered: {stage.stage_name!r}")
        self._stages.append(stage)

    def run(
        self,
        video_path: Path | str,
        *,
        source_teacher_id: str,
        subject: str,
        roi_config: Optional[ROIConfig] = None,
        chat_replay_path: Optional[Path | str] = None,
    ) -> PipelineRunResult:
        """Execute or resume all registered stages for ``video_path``."""
        context = PipelineContext(
            settings=self.settings,
            state_db=self.state_db,
            video_path=Path(video_path),
            source_teacher_id=source_teacher_id,
            subject=subject,
            roi_config=roi_config or ROIConfig(),
            chat_replay_path=Path(chat_replay_path) if chat_replay_path is not None else None,
            registered_stage_names=self.stage_names,
        )

        first_stage = self._stages[0]
        if isinstance(first_stage, IngestStage):
            first_stage.initialize_context_job(context)
        else:
            IngestStage(settings=self.settings).initialize_context_job(context)

        job = context.require_job()
        self.state_db.ensure_stages(job.job_id, self.stage_names)
        self.usage.failure = None
        mock_file = self.settings.artifacts_dir / job.job_id / MOCK_FILE
        mock_file.unlink(missing_ok=True)  # an interrupted run must not keep an older "all real" mark

        executed_stages: list[str] = []
        skipped_stages: list[str] = []
        executed_set: set[str] = set()
        effective_hashes: dict[str, str] = {}
        preceding_names: list[str] = []

        for stage in self._stages:
            own_hash = stage.compute_input_hash(context) + self.hash_salts.get(stage.stage_name, "")
            deps = (
                tuple(preceding_names)
                if stage.upstream_stages is None
                else stage.upstream_stages
            )
            dep_chain = "|".join(
                f"{dep}:{effective_hashes[dep]}" for dep in deps if dep in effective_hashes
            )
            effective_hash = hashlib.sha256(
                f"{own_hash}||{dep_chain}".encode("utf-8")
            ).hexdigest()
            effective_hashes[stage.stage_name] = effective_hash
            preceding_names.append(stage.stage_name)

            upstream_reran = any(dep in executed_set for dep in deps)
            if upstream_reran:
                self.state_db.mark_stage_pending(job.job_id, stage.stage_name)
            elif self.state_db.can_skip_stage(
                job.job_id,
                stage.stage_name,
                expected_input_hash=effective_hash,
            ):
                checkpoint = self.state_db.get_stage(job.job_id, stage.stage_name)
                if checkpoint is not None and checkpoint.artifact_path is not None:
                    try:
                        cached_artifact = stage.load_cached(Path(checkpoint.artifact_path))
                        if isinstance(cached_artifact, IngestArtifact):
                            cached_artifact = cached_artifact.model_copy(
                                update={
                                    "roi_config": context.roi_config,
                                    "reused_existing_job": context.reused_existing_job,
                                }
                            )
                        context.artifacts[stage.stage_name] = cached_artifact
                        context.job = self.state_db.get_job(job.job_id) or context.job
                        skipped_stages.append(stage.stage_name)
                        continue
                    except Exception:
                        # Truncated or corrupted cached artifact JSON -> invalidate and rerun stage
                        self.state_db.mark_stage_pending(job.job_id, stage.stage_name)

            try:
                result = stage.execute(context)
                if self.usage.failure is not None:  # the stage swallowed it: discard the degraded output
                    result.artifact_path.unlink(missing_ok=True)
                    raise self.usage.failure
                self.state_db.save_stage_done(
                    job.job_id,
                    stage.stage_name,
                    result.artifact_path,
                    result.artifact,
                    extra_artifacts=result.extra_artifacts,
                    input_hash=effective_hash,
                )
                context.artifacts[stage.stage_name] = result.artifact
                context.job = self.state_db.get_job(job.job_id) or context.job
                executed_stages.append(stage.stage_name)
                executed_set.add(stage.stage_name)
            except Exception as exc:
                self.state_db.mark_stage_failed(job.job_id, stage.stage_name, str(exc))
                raise

        if "s5_verify_sanitize" in self.stage_names:
            atomic_write_text(
                self.settings.artifacts_dir / job.job_id / TERMS_FILE, terms_fingerprint(self.settings)
            )
        atomic_write_text(mock_file, json.dumps(sorted(self.mock_providers)))
        completed_job = self.state_db.mark_job_done(job.job_id)
        return PipelineRunResult(
            job=completed_job,
            job_id=completed_job.job_id,
            reused_existing_job=context.reused_existing_job,
            executed_stages=executed_stages,
            skipped_stages=skipped_stages,
            artifacts=dict(context.artifacts),
        )


def build_pipeline(settings: Optional[DistillationSettings] = None) -> DistillationPipeline:
    """Full s0..s6 pipeline for ``settings``."""
    settings = settings or DistillationSettings()
    llm = build_llm_adapter(settings.llm_provider, settings)
    ocr = build_ocr_adapter(settings)  # both refuse here, before any stage, without upload consent
    asr = build_asr_adapter(settings)
    pipeline = DistillationPipeline(
        settings=settings,
        asr_adapter=asr,
        ocr_adapter=ocr,
        extra_stages=[
            AlignPruneStage(llm, settings),
            ExtractPedagogyStage(llm),
            VerifySanitizeStage(),
            IndexExportStage(),
        ],
    )
    for name, adapter, mock_type in (("asr", asr, MockASR), ("ocr", ocr, MockOCRAdapter), ("llm", llm, MockLLMAdapter)):
        if isinstance(adapter, mock_type):
            pipeline.mock_providers.add(name)
    for adapter in (llm, ocr):
        if client := getattr(adapter, "client", None):
            client.usage = pipeline.usage  # one budget for OCR and LLM
    if isinstance(ocr, VisionLLMOCRAdapter):
        pipeline.hash_salts["s2_keyframe_ocr"] = ocr.identity
    if client := getattr(llm, "client", None):
        pipeline.hash_salts["s3_align_prune"] = client.identity()
    return pipeline
