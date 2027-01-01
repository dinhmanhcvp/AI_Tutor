"""Artifacts exchanged between Stage 3 (align), Stage 4 (extract) and Stage 5 (verify)."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from distillation.backend_bridge import PreVerifiedProblem
from distillation.schemas.aligned import AlignedChunk, PedagogicalSegment
from distillation.schemas.distilled import MathPronunciationEntry, MisconceptionNode, StyleCard

RejectedItemType = Literal["claim", "style_card", "misconception", "pronunciation", "problem", "llm_output"]


class AlignStageOutput(BaseModel):
    """Stage 3 artifact. Pruned chunks stay in the list with ``keep=False``."""

    job_id: str = Field(min_length=1)
    source_teacher_id: str
    subject: str = Field(min_length=1)
    chunks: list[AlignedChunk] = Field(default_factory=list)


class MathStepClaim(BaseModel):
    """One mathematical statement the teacher made in the video, not yet trusted."""

    claim_id: str = Field(min_length=1)
    chunk_id: str = Field(min_length=1)
    timestamp_sec: float = Field(ge=0.0)
    # Claims about the same equation share a group_key; a correction only replaces its own group.
    group_key: str = Field(min_length=1)
    latex: str = Field(min_length=1)
    sympy_check: str = ""  # Empty means "could not be expressed", which Stage 5 treats as a failure.


class MisconceptionCandidate(BaseModel):
    """Misconception plus the evidence Stage 5 must verify before trusting it."""

    node: MisconceptionNode
    counterexample_check: str = ""
    source_claim_ids: list[str] = Field(default_factory=list)


class IsomorphicProblemCandidate(BaseModel):
    """New problem with changed numbers. ``problem.verified`` is meaningless until Stage 5."""

    problem: PreVerifiedProblem
    source_claim_ids: list[str] = Field(default_factory=list)


class RejectedItem(BaseModel):
    """Audit record of a dropped item. Only Stage 5 writes it to disk, after de-identification."""

    item_id: str = Field(min_length=1)
    item_type: RejectedItemType
    stage: str = Field(min_length=1)
    reason: str = Field(min_length=1)
    timestamp_sec: Optional[float] = Field(default=None, ge=0.0)
    payload: dict[str, Any] = Field(default_factory=dict)


class ExtractionStageOutput(BaseModel):
    """Stage 4 artifact: unverified candidates, never exported directly."""

    job_id: str = Field(min_length=1)
    source_teacher_id: str
    subject: str = Field(min_length=1)
    chunks: list[AlignedChunk] = Field(default_factory=list)  # Kept chunks, for the 30 s lookahead.
    segments: list[PedagogicalSegment] = Field(default_factory=list)
    claims: list[MathStepClaim] = Field(default_factory=list)
    style_cards: list[StyleCard] = Field(default_factory=list)
    misconceptions: list[MisconceptionCandidate] = Field(default_factory=list)
    pronunciations: list[MathPronunciationEntry] = Field(default_factory=list)
    problems: list[IsomorphicProblemCandidate] = Field(default_factory=list)
    rejected: list[RejectedItem] = Field(default_factory=list)


class VerifiedAssets(BaseModel):
    """Stage 5 artifact: the only input Stage 6 may export."""

    job_id: str = Field(min_length=1)
    source_teacher_id: str
    subject: str = Field(min_length=1)
    claims: list[MathStepClaim] = Field(default_factory=list)
    style_cards: list[StyleCard] = Field(default_factory=list)
    misconceptions: list[MisconceptionNode] = Field(default_factory=list)
    pronunciations: list[MathPronunciationEntry] = Field(default_factory=list)
    problems: list[PreVerifiedProblem] = Field(default_factory=list)
    pending_count: int = Field(default=0, ge=0)
    rejected_count: int = Field(default=0, ge=0)
    warnings: list[str] = Field(default_factory=list)
