"""Schemas, content hashing, and decision persistence for human-reviewed theory assets."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from distillation.backend_bridge import PreVerifiedProblem
from distillation.schemas.distilled import MisconceptionNode
from distillation.state_db import atomic_write_json

TheoryItemType = Literal["misconception", "problem"]
ReviewDecisionChoice = Literal["approved", "rejected"]
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class CorruptDecisionsError(ValueError):
    """Raised when ``decisions.json`` exists on disk but cannot be parsed or validated."""


class CorruptPendingQueueError(ValueError):
    """Raised when ``<job_id>_pending.json`` exists on disk but cannot be parsed or validated."""


def _sha256_canonical(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def misconception_content_hash(node: MisconceptionNode) -> str:
    """Hash all pedagogical content of ``node`` (excluding job-scoped id and frequency counter)."""
    return _sha256_canonical(
        {
            "item_type": "misconception",
            "subject": node.subject,
            "topic_tag": node.topic_tag,
            "prerequisite_concepts": list(node.prerequisite_concepts),
            "trap_name": node.trap_name,
            "student_symptom_patterns": list(node.student_symptom_patterns),
            "root_cause": node.root_cause,
            "intuitive_remediation": node.intuitive_remediation,
            "verified_counterexample_latex": node.verified_counterexample_latex,
        }
    )


def problem_content_hash(problem: PreVerifiedProblem) -> str:
    """Hash all pedagogical content of ``problem`` (excluding job-scoped ids)."""
    return _sha256_canonical(
        {
            "item_type": "problem",
            "subject": problem.subject,
            "topic_tag": problem.topic_tag,
            "difficulty": problem.difficulty,
            "statement_latex": problem.statement_latex,
            "options": dict(sorted(problem.options.items())),
            "correct_option": problem.correct_option,
            "trap_option": problem.trap_option,
            "trap_explanation": problem.trap_explanation,
            "verified_steps": [
                {
                    "latex": step.latex,
                    "sympy_check": step.sympy_check,
                    "key_point": step.key_point,
                    "highlight_target": step.highlight_target,
                }
                for step in problem.verified_steps
            ],
            "common_student_questions": [
                {
                    "q_pattern": q.q_pattern,
                    "verified_answer": q.verified_answer,
                }
                for q in problem.common_student_questions
            ],
            "diagnostic_questions": [
                {
                    "statement_latex": d.statement_latex,
                    "options": dict(sorted(d.options.items())),
                    "correct_option": d.correct_option,
                    "trap_option": d.trap_option,
                    "misconception_note": d.misconception_note,
                }
                for d in problem.diagnostic_questions
            ],
        }
    )


class PendingTheoryQueue(BaseModel):
    """Per-job queue of sanitized theory items that SymPy could not verify."""

    model_config = ConfigDict(extra="forbid")

    job_id: str = Field(min_length=1)
    misconceptions: list[MisconceptionNode] = Field(default_factory=list)
    problems: list[PreVerifiedProblem] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_unverified_flags(self) -> PendingTheoryQueue:
        if any(node.sympy_verified for node in self.misconceptions):
            raise ValueError("Pending theory misconceptions must have sympy_verified=False.")
        if any(problem.verified for problem in self.problems):
            raise ValueError("Pending theory problems must have verified=False.")
        return self

    @property
    def total_count(self) -> int:
        return len(self.misconceptions) + len(self.problems)


class ReviewDecisionRecord(BaseModel):
    """One human decision keyed by the content SHA-256 of a pending theory item."""

    model_config = ConfigDict(extra="forbid")

    decision: ReviewDecisionChoice
    item_type: TheoryItemType
    updated_at: str = Field(min_length=1)


class ReviewedMisconceptionNode(MisconceptionNode):
    """Exported human-approved theory misconception; SymPy flag remains False."""

    model_config = ConfigDict(extra="forbid")

    sympy_verified: Literal[False] = False
    human_approved: Literal[True] = True


class ReviewedTheoryProblem(PreVerifiedProblem):
    """Exported human-approved theory problem; SymPy flag remains False."""

    model_config = ConfigDict(extra="forbid")

    verified: Literal[False] = False
    human_approved: Literal[True] = True


class ReviewedTheoryBundle(BaseModel):
    """Schema of ``reviewed_theory.json`` written by ``export-to-tutor``."""

    model_config = ConfigDict(extra="forbid")

    version: str = "1.0.0"
    misconceptions: list[ReviewedMisconceptionNode] = Field(default_factory=list)
    problems: list[ReviewedTheoryProblem] = Field(default_factory=list)


def load_pending_queue(path: Path) -> PendingTheoryQueue:
    """Load and validate ``<job_id>_pending.json``, raising ``CorruptPendingQueueError`` on bad data."""
    try:
        raw_text = path.read_text(encoding="utf-8")
        return PendingTheoryQueue.model_validate_json(raw_text)
    except (OSError, UnicodeDecodeError, ValidationError, ValueError) as exc:
        raise CorruptPendingQueueError(f"Corrupt pending queue file {path}: {exc}") from exc


def load_review_decisions(path: Path) -> dict[str, ReviewDecisionRecord]:
    """Load ``decisions.json`` if it exists; raise ``CorruptDecisionsError`` if unreadable or invalid."""
    if not path.exists():
        return {}
    if not path.is_file():
        raise CorruptDecisionsError(f"Decisions path is not a regular file: {path}")
    try:
        raw_text = path.read_text(encoding="utf-8")
        parsed = json.loads(raw_text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CorruptDecisionsError(f"Corrupt decisions.json: {exc}") from exc

    if not isinstance(parsed, dict):
        raise CorruptDecisionsError("decisions.json root must be a JSON object.")

    decisions: dict[str, ReviewDecisionRecord] = {}
    for key, value in parsed.items():
        if not isinstance(key, str) or not _SHA256_RE.fullmatch(key):
            raise CorruptDecisionsError(f"Invalid content hash key in decisions.json: {key!r}")
        if not isinstance(value, dict):
            raise CorruptDecisionsError("Decision entry must be a JSON object.")
        try:
            decisions[key] = ReviewDecisionRecord.model_validate(value)
        except ValidationError as exc:
            raise CorruptDecisionsError(f"Invalid decision entry for {key}: {exc}") from exc
    return decisions


def save_review_decisions(path: Path, decisions: Mapping[str, ReviewDecisionRecord]) -> Path:
    """Atomically persist ``decisions`` sorted by content hash."""
    serialized = {key: decisions[key].model_dump(mode="json") for key in sorted(decisions)}
    return atomic_write_json(path, serialized)
