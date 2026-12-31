"""Pydantic v2 schemas for distilled pedagogical knowledge assets (Spec Section 3)."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

FSMStateTag = Literal[
    "INTRO_HOOK",
    "PROBLEM_FRAMING",
    "TRAP_WARNING",
    "STEP_EXPLANATION",
    "INTUITION_ANALOGY",
    "CHAT_QA_HANDLING",
    "TRANSITION",
]


class StyleCard(BaseModel):
    """Distilled pedagogical phrasing move stripped of teacher-identifying markers."""

    card_id: str = Field(min_length=1)
    fsm_state: FSMStateTag
    subject: str = Field(min_length=1)
    topic_tag: str = Field(min_length=1)
    trigger_situation: str = Field(min_length=1)
    pedagogical_move: str = Field(min_length=1)
    rewritten_templates: list[str]
    max_words_recommended: int = Field(ge=8, le=60)
    tone_tags: list[str]
    source_count: int = Field(default=1, ge=1)


class MisconceptionNode(BaseModel):
    """SymPy-verified student misconception node for Q&A diagnosis and remediation."""

    node_id: str = Field(min_length=1)
    subject: str = Field(min_length=1)
    topic_tag: str = Field(min_length=1)
    prerequisite_concepts: list[str]
    trap_name: str = Field(min_length=1)
    student_symptom_patterns: list[str]
    root_cause: str = Field(min_length=1)
    intuitive_remediation: str = Field(min_length=1)
    verified_counterexample_latex: Optional[str] = None
    sympy_verified: bool
    observed_frequency: int = Field(default=1, ge=1)


class MathPronunciationEntry(BaseModel):
    """Natural Vietnamese pronunciation rule mapping a LaTeX pattern to spoken form."""

    latex_pattern: str = Field(min_length=1)
    spoken_vi: str = Field(min_length=1)
    domain: Literal["math", "physics"]
    example_context: str
    frequency: int = Field(default=1, ge=1)
    approved: bool = False


class PacingTelemetry(BaseModel):
    """Aggregated speaking rate, turn length, and question-pause statistics."""

    total_videos_processed: int = Field(ge=0)
    total_clean_teaching_minutes: float = Field(ge=0.0)
    recommended_wpm_range: tuple[int, int]
    avg_words_per_turn_by_state: dict[FSMStateTag, int]
    avg_pause_after_question_sec: float = Field(ge=0.0)


# Compatibility aliases matching Spec Section 1 overview naming
LexiconEntry = MathPronunciationEntry
Telemetry = PacingTelemetry
