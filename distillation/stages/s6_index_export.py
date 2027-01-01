"""Stage 6: merge verified assets of many jobs and export them atomically."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import tempfile
import time
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Callable

import numpy as np
from pydantic import BaseModel, Field

import distillation.backend_bridge  # noqa: F401  (puts backend/ on sys.path)
from app.core.text_embedding import EMBEDDING_NAME, embed_text
from app.schemas.problem import ProblemBank
from app.tools.math_tts_normalizer import FORBIDDEN_LATEX_CHARS, VietnameseMathTTSNormalizer
from distillation.deidentify import Deidentifier
from distillation.schemas.aligned import PedagogicalSegment
from distillation.schemas.distilled import MisconceptionNode, PacingTelemetry
from distillation.schemas.extraction import VerifiedAssets
from distillation.schemas.raw import ASRStageOutput
from distillation.schemas.review import (
    PendingTheoryQueue,
    ReviewDecisionRecord,
    ReviewedMisconceptionNode,
    ReviewedTheoryBundle,
    ReviewedTheoryProblem,
    misconception_content_hash,
    problem_content_hash,
)
from distillation.stages.base import (
    BasePipelineStage,
    PipelineContext,
    StageExecutionResult,
    hash_stage_inputs,
)

MERGE_THRESHOLD = 0.88
COLLECTION_NAME = "style_cards"
CHROMA_DIR = "chroma_style_db"
# Windows scanners and indexers hold files briefly; waits sum to just under 2 s.
RENAME_RETRY_DELAYS = (0.05, 0.1, 0.2, 0.4, 0.8, 0.4)
PROBLEMS_FILE = "isomorphic_problems.json"
REVIEWED_THEORY_FILE = "reviewed_theory.json"
MANAGED_NAMES = (
    "style_cards.json",
    "misconception_graph.json",
    "math_tts_lexicon.json",
    "pacing_telemetry.json",
    PROBLEMS_FILE,
    REVIEWED_THEORY_FILE,
    CHROMA_DIR,
)


class ExportError(RuntimeError):
    """Export refused; nothing was written."""


class JobExport(BaseModel):
    assets: VerifiedAssets
    asr: ASRStageOutput
    segments: list[PedagogicalSegment] = Field(default_factory=list)


class ExportReport(BaseModel):
    out_dir: str
    counts: dict[str, int] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    conflicts: list[str] = Field(default_factory=list)
    theory_approved: int = 0
    theory_undecided: int = 0
    theory_rejected: int = 0


def _canon(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def _fold(text: str) -> str:
    return " ".join(text.casefold().split())


def _union(*lists: Iterable[str]) -> list[str]:
    return sorted({item for items in lists for item in items})


def _unique_ids(items: list[dict], field: str) -> list[dict]:
    """Suffix colliding ids with a content hash, then sort by id."""
    seen: set[str] = set()
    for item in sorted(items, key=_canon):
        if item[field] in seen:
            item[field] += "-" + hashlib.sha256(_canon(item).encode()).hexdigest()[:8]
        seen.add(item[field])
    return sorted(items, key=lambda item: item[field])


def _check_verified(jobs: list[JobExport]) -> None:
    bad = []
    for job in jobs:
        bad += [f"misconception {n.node_id}" for n in job.assets.misconceptions if not n.sympy_verified]
        bad += [f"problem {p.problem_id}" for p in job.assets.problems if not p.verified]
    if bad:
        raise ExportError("unverified items refused: " + ", ".join(sorted(bad)))


def _merge_style_cards(jobs: list[JobExport]) -> list[dict]:
    groups: dict[tuple, list[tuple[dict, str]]] = {}
    for job in jobs:
        for card in job.assets.style_cards:
            key = (card.fsm_state, card.subject) + tuple(
                _fold(t) for t in (card.topic_tag, card.trigger_situation, card.pedagogical_move)
            )
            groups.setdefault(key, []).append((card.model_dump(), job.assets.source_teacher_id))
    merged = []
    for members in groups.values():
        cards = sorted((card for card, _ in members), key=_canon)
        card = dict(min(cards, key=lambda c: c["card_id"]))
        card["rewritten_templates"] = _union(*(c["rewritten_templates"] for c in cards))
        card["tone_tags"] = _union(*(c["tone_tags"] for c in cards))
        # shortcut: counts only the teachers in this export run; a card's incoming source_count is ignored.
        card["source_count"] = len({teacher for _, teacher in members})
        merged.append(card)
    return _unique_ids(merged, "card_id")


def _merge_misconception_nodes(raw_nodes: list[dict]) -> list[dict]:
    nodes = [dict(node) for node in raw_nodes]
    nodes.sort(key=lambda n: (-n["observed_frequency"], n["node_id"], _canon(n)))
    # Compare against the cluster representative only, so similarity never chains A~B~C.
    clusters: list[tuple[list[float], dict]] = []
    for node in nodes:
        vector = embed_text(f"{node['trap_name']} {node['root_cause']}")
        for other_vector, target in clusters:
            if target["subject"] != node["subject"] or math.sumprod(vector, other_vector) <= MERGE_THRESHOLD:
                continue
            target["observed_frequency"] += node["observed_frequency"]
            for field in ("prerequisite_concepts", "student_symptom_patterns"):
                target[field] = _union(target[field], node[field])
            target["verified_counterexample_latex"] = (
                target["verified_counterexample_latex"] or node["verified_counterexample_latex"]
            )
            break
        else:
            for field in ("prerequisite_concepts", "student_symptom_patterns"):
                node[field] = _union(node[field])
            clusters.append((vector, node))
    return _unique_ids([node for _, node in clusters], "node_id")


def _merge_misconceptions(jobs: list[JobExport]) -> list[dict]:
    return _merge_misconception_nodes([node.model_dump() for job in jobs for node in job.assets.misconceptions])


def _merge_lexicon(jobs: list[JobExport], report: ExportReport) -> list[dict]:
    normalizer = VietnameseMathTTSNormalizer()
    entries: dict[tuple[str, str, str], dict] = {}
    dumped = [e.model_dump() for job in jobs for e in job.assets.pronunciations]
    for entry in sorted(dumped, key=_canon):
        key = (entry["latex_pattern"], entry["spoken_vi"], entry["domain"])
        if key not in entries:
            entries[key] = entry
        else:
            entries[key]["frequency"] += entry["frequency"]
            entries[key]["approved"] |= entry["approved"]

    readings: dict[tuple[str, str], list[dict]] = {}
    for (pattern, spoken, domain), entry in sorted(entries.items()):
        # Both the raw reading and its normalized form must be free of LaTeX characters.
        speech = spoken + normalizer.normalize(spoken)
        if any(char in speech for char in FORBIDDEN_LATEX_CHARS):
            report.warnings.append(f"lexicon reading with LaTeX characters dropped: {pattern!r} -> {spoken!r}")
            continue
        readings.setdefault((pattern, domain), []).append(entry)

    result = []
    for (pattern, domain), options in sorted(readings.items()):
        eligible = [e for e in options if e["frequency"] >= 2 or e["approved"]]
        if not eligible:
            continue
        best = min(eligible, key=lambda e: (-e["frequency"], not e["approved"], e["spoken_vi"]))
        if len(options) > 1:
            others = [e["spoken_vi"] for e in options if e is not best]
            report.conflicts.append(f"{pattern!r} ({domain}): kept {best['spoken_vi']!r}, dropped {others}")
        result.append(best)
    return result


def _telemetry(jobs: list[JobExport]) -> PacingTelemetry:
    wpm: list[float] = []
    pauses: list[float] = []
    seconds = 0.0
    words: dict[str, list[int]] = {}
    for job in jobs:
        prosody = job.asr.prosody
        wpm += [v for v in (prosody.phase_wpm_values or [prosody.speaking_rate_wpm]) if v > 0]
        pauses += prosody.post_question_pauses_sec
        for segment in {s.segment_id: s for s in job.segments}.values():
            seconds += max(0.0, segment.end_sec - segment.start_sec)
            words.setdefault(segment.fsm_state, []).append(len(segment.resolved_text.split()))
    low, high = (round(float(v)) for v in np.percentile(wpm, [50, 75])) if wpm else (0, 0)
    return PacingTelemetry(
        total_videos_processed=len(jobs),
        total_clean_teaching_minutes=round(seconds / 60.0, 3),
        recommended_wpm_range=(low, high),
        avg_words_per_turn_by_state={k: round(sum(v) / len(v)) for k, v in sorted(words.items())},
        avg_pause_after_question_sec=round(math.fsum(pauses) / len(pauses), 3) if pauses else 0.0,
    )


def _merge_problems(jobs: list[JobExport], report: ExportReport) -> list[dict]:
    problems: dict[str, dict] = {}
    for dumped in sorted((p.model_dump() for job in jobs for p in job.assets.problems), key=_canon):
        kept = problems.setdefault(dumped["problem_id"], dumped)
        if kept != dumped:
            report.warnings.append(f"conflicting problem_id {dumped['problem_id']!r}: kept one version")
    return [problems[key] for key in sorted(problems)]


def _check_no_teacher_ids(jobs: list[JobExport], payload: str) -> None:
    for teacher in {job.assets.source_teacher_id for job in jobs if job.assets.source_teacher_id}:
        needle = _canon(teacher)[1:-1]
        if re.search(rf"(?<![^\W_]){re.escape(needle)}(?![^\W_])", payload, re.IGNORECASE):
            # The id itself stays out of the message, which may end up in logs or the state DB.
            raise ExportError("a source_teacher_id appears inside exported content")


def _write_chroma(path: Path, cards: list[dict]) -> None:
    import chromadb
    from chromadb.config import Settings

    client = chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False))
    try:
        # embedding_function=None: the default one downloads an ONNX model.
        collection = client.create_collection(
            COLLECTION_NAME, embedding_function=None, metadata={"hnsw:space": "cosine"}
        )
        if cards:
            step = client.get_max_batch_size()
            for start in range(0, len(cards), step):
                batch = cards[start : start + step]
                collection.add(
                    ids=[c["card_id"] for c in batch],
                    documents=[_canon(c) for c in batch],
                    embeddings=[embed_text(f"{c['trigger_situation']} {c['pedagogical_move']}") for c in batch],
                    metadatas=[
                        {k: c[k] for k in ("fsm_state", "subject", "topic_tag", "trigger_situation")}
                        | {"embedding_name": EMBEDDING_NAME}
                        for c in batch
                    ],
                )
    finally:
        client.close()  # Windows keeps the files locked otherwise and the directory swap fails.


def _rename(source: Path, target: Path, sleep: Callable[[float], None]) -> None:
    for delay in RENAME_RETRY_DELAYS:
        try:
            os.replace(source, target)
            return
        except PermissionError:
            sleep(delay)
    os.replace(source, target)


def _publish(out_dir: Path, files: dict[str, str], cards: list[dict], sleep: Callable[[float], None]) -> None:
    """Build the new directory beside ``out_dir`` and swap it in."""
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    backup = out_dir.with_name(f".{out_dir.name}.old")
    if backup.exists():
        if out_dir.exists():
            shutil.rmtree(backup)
        else:
            _rename(backup, out_dir, sleep)  # A previous run died between the two renames.
    staging = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}.new-", dir=out_dir.parent))
    try:
        if out_dir.exists():
            # Carry over files this stage does not own.
            shutil.copytree(
                out_dir,
                staging,
                dirs_exist_ok=True,
                ignore=lambda folder, names: MANAGED_NAMES if Path(folder) == out_dir else (),
            )
        for name, text in files.items():
            (staging / name).write_text(text, encoding="utf-8", newline="\n")
        _write_chroma(staging / CHROMA_DIR, cards)
        # shortcut: two renames, not one atomic swap; readers may briefly see no directory.
        if out_dir.exists():
            _rename(out_dir, backup, sleep)
        try:
            _rename(staging, out_dir, sleep)
        except OSError:
            if backup.exists():
                _rename(backup, out_dir, sleep)
            raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    shutil.rmtree(backup, ignore_errors=True)


def _collect_reviewed_theory(
    jobs: list[JobExport],
    pending_queues: Iterable[PendingTheoryQueue],
    decisions: Mapping[str, ReviewDecisionRecord],
    forbidden_terms: Iterable[str],
    report: ExportReport,
) -> ReviewedTheoryBundle:
    valid_job_ids = {job.assets.job_id for job in jobs}
    queues_by_job: dict[str, PendingTheoryQueue] = {}
    for queue in sorted(pending_queues, key=lambda q: _canon(q.model_dump(mode="json"))):
        if valid_job_ids and queue.job_id not in valid_job_ids:
            continue
        queues_by_job.setdefault(queue.job_id, queue)

    approved_nodes: list[MisconceptionNode] = []
    approved_problems_by_hash: dict[str, dict[str, Any]] = {}
    undecided_hashes: set[str] = set()
    rejected_hashes: set[str] = set()

    for job_id in sorted(queues_by_job):
        queue = queues_by_job[job_id]
        for node in queue.misconceptions:
            if node.sympy_verified:
                raise ExportError(f"pending theory misconception {node.node_id} cannot have sympy_verified=True")
            content_hash = misconception_content_hash(node)
            record = decisions.get(content_hash)
            if record is None:
                undecided_hashes.add(content_hash)
            elif record.decision == "rejected":
                rejected_hashes.add(content_hash)
            elif record.decision == "approved":
                approved_nodes.append(node)
        for problem in queue.problems:
            if problem.verified:
                raise ExportError(f"pending theory problem {problem.problem_id} cannot have verified=True")
            content_hash = problem_content_hash(problem)
            record = decisions.get(content_hash)
            if record is None:
                undecided_hashes.add(content_hash)
            elif record.decision == "rejected":
                rejected_hashes.add(content_hash)
            elif record.decision == "approved":
                dumped = problem.model_dump(mode="json")
                existing = approved_problems_by_hash.get(content_hash)
                if existing is None or _canon(dumped) < _canon(existing):
                    approved_problems_by_hash[content_hash] = dumped

    merged_nodes = [
        ReviewedMisconceptionNode.model_validate({**node, "sympy_verified": False, "human_approved": True})
        for node in _merge_misconception_nodes([n.model_dump(mode="json") for n in approved_nodes])
    ]
    deduped_problems = _unique_ids(list(approved_problems_by_hash.values()), "problem_id")
    merged_problems = [
        ReviewedTheoryProblem.model_validate({**prob, "verified": False, "human_approved": True})
        for prob in deduped_problems
    ]
    bundle = ReviewedTheoryBundle(
        version="1.0.0",
        misconceptions=merged_nodes,
        problems=merged_problems,
    )

    deid = Deidentifier(forbidden_terms)
    leaks = deid.leaks(bundle.model_dump(mode="json"))
    if leaks:
        raise ExportError(f"identifying or forbidden content in {REVIEWED_THEORY_FILE}: {', '.join(sorted(leaks))}")

    report.theory_approved = len(bundle.misconceptions) + len(bundle.problems)
    report.theory_undecided = len(undecided_hashes)
    report.theory_rejected = len(rejected_hashes)
    if report.theory_undecided or report.theory_rejected:
        report.warnings.append(
            f"Lý thuyết không xuất: {report.theory_undecided} chưa quyết, {report.theory_rejected} đã bỏ."
        )
    return bundle


def export_assets(
    jobs: list[JobExport],
    out_dir: Path,
    *,
    min_sources: int = 1,
    pending_queues: Iterable[PendingTheoryQueue] = (),
    decisions: Mapping[str, ReviewDecisionRecord] = {},
    forbidden_terms: Iterable[str] = (),
    sleep: Callable[[float], None] = time.sleep,
) -> ExportReport:
    """Merge ``jobs`` and replace the managed files in ``out_dir``."""
    out_dir = Path(out_dir).resolve()
    _check_verified(jobs)
    unique: dict[str, JobExport] = {}
    for job in sorted(jobs, key=lambda j: _canon(j.model_dump(mode="json"))):
        unique.setdefault(job.assets.job_id, job)
    jobs = [unique[key] for key in sorted(unique)]
    sources = len({job.assets.source_teacher_id for job in jobs})
    if sources < min_sources:
        raise ExportError(f"only {sources} distinct source(s), need {min_sources}")

    report = ExportReport(out_dir=str(out_dir))
    cards = _merge_style_cards(jobs)
    collections = {
        "style_cards.json": cards,
        "misconception_graph.json": _merge_misconceptions(jobs),
        "math_tts_lexicon.json": _merge_lexicon(jobs, report),
    }
    documents: dict[str, Any] = {name: {"version": "1.0.0", "items": items} for name, items in collections.items()}
    documents["pacing_telemetry.json"] = _telemetry(jobs).model_dump(mode="json")
    problems = _merge_problems(jobs, report)
    if problems:
        documents[PROBLEMS_FILE] = ProblemBank(problems=problems).model_dump(mode="json")
    else:
        report.warnings.append(f"no verified problems: {PROBLEMS_FILE} not written")

    reviewed_bundle = _collect_reviewed_theory(jobs, pending_queues, decisions, forbidden_terms, report)
    if reviewed_bundle.misconceptions or reviewed_bundle.problems:
        documents[REVIEWED_THEORY_FILE] = reviewed_bundle.model_dump(mode="json")

    if any(str(term).strip() for term in forbidden_terms):
        term_leaks = Deidentifier(forbidden_terms).leaks(documents)
        if "name" in term_leaks:
            raise ExportError("a forbidden_terms entry appears inside exported content")

    files = {
        name: json.dumps(doc, sort_keys=True, ensure_ascii=False, indent=2) + "\n"
        for name, doc in documents.items()
    }
    _check_no_teacher_ids(jobs, "\n".join(files.values()))
    _publish(out_dir, files, cards, sleep)
    report.counts = {name: len(items) for name, items in collections.items()} | {PROBLEMS_FILE: len(problems)}
    if reviewed_bundle.misconceptions or reviewed_bundle.problems:
        report.counts[REVIEWED_THEORY_FILE] = report.theory_approved
    return report


class IndexExportStage(BasePipelineStage):
    """Per-job export into the workspace; the multi-job export is ``export_assets``."""

    stage_name = "s6_index_export"
    upstream_stages = ("s1_asr_prosody", "s4_extract_pedagogy", "s5_verify_sanitize")

    def compute_input_hash(self, context: PipelineContext) -> str:
        payload: dict[str, Any] = {"stage": self.stage_name}
        for name in self.upstream_stages or ():
            artifact = context.artifacts.get(name)
            payload[name] = artifact.model_dump(mode="json") if artifact is not None else None
        return hash_stage_inputs(payload)

    def load_cached(self, artifact_path: Path) -> ExportReport:
        return ExportReport.model_validate_json(artifact_path.read_text(encoding="utf-8"))

    def execute(self, context: PipelineContext) -> StageExecutionResult:
        missing = [n for n in self.upstream_stages or () if n not in context.artifacts]
        if missing:
            raise RuntimeError(f"{self.stage_name} needs upstream artifacts: {missing}")
        job = JobExport(
            assets=context.artifacts["s5_verify_sanitize"],
            asr=context.artifacts["s1_asr_prosody"],
            segments=context.artifacts["s4_extract_pedagogy"].segments,
        )
        out_dir = context.settings.artifacts_dir / context.require_job().job_id / "export"
        report = export_assets([job], out_dir)
        return StageExecutionResult(artifact=report, artifact_path=context.stage_artifact_path(self.stage_name))
