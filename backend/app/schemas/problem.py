"""Pydantic v2 schemas for pre-verified math problems and mini-diagnostics."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

OptionKey = Literal["A", "B", "C", "D"]
DifficultyLevel = Literal["easy", "medium", "hard"]
EXPECTED_OPTIONS: frozenset[OptionKey] = frozenset(("A", "B", "C", "D"))


class VerifiedStep(BaseModel):
    """A pre-verified pedagogical solution step backed by a SymPy assertion."""

    model_config = ConfigDict(extra="forbid")

    step_id: str = Field(min_length=1)
    latex: str = Field(min_length=1)
    sympy_check: str = Field(min_length=1)
    key_point: str = Field(min_length=1)
    highlight_target: Optional[str] = None


class CommonStudentQuestion(BaseModel):
    """Pre-authored FAQ entry for a problem to ensure zero-hallucination Q&A."""

    model_config = ConfigDict(extra="forbid")

    q_pattern: str = Field(min_length=1)
    verified_answer: str = Field(min_length=1)


class DiagnosticQuestion(BaseModel):
    """Short variant question used in the /check mobile mini-diagnostic funnel."""

    model_config = ConfigDict(extra="forbid")

    diag_id: str = Field(min_length=1)
    statement_latex: str = Field(min_length=1)
    options: dict[OptionKey, str]
    correct_option: OptionKey
    trap_option: OptionKey
    misconception_note: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_options_and_trap(self) -> DiagnosticQuestion:
        if set(self.options.keys()) != EXPECTED_OPTIONS:
            raise ValueError("DiagnosticQuestion options must contain exactly keys A, B, C, D.")
        if self.correct_option == self.trap_option:
            raise ValueError("correct_option and trap_option must be distinct.")
        return self


class PreVerifiedProblem(BaseModel):
    """Pre-verified livestream problem with trap metadata and SymPy-checked steps."""

    model_config = ConfigDict(extra="forbid")

    problem_id: str = Field(min_length=1)
    subject: str = Field(min_length=1)
    topic_tag: str = Field(min_length=1)
    difficulty: DifficultyLevel
    verified: bool = True
    statement_latex: str = Field(min_length=1)
    options: dict[OptionKey, str]
    correct_option: OptionKey
    trap_option: OptionKey
    trap_explanation: str = Field(min_length=1)
    verified_steps: list[VerifiedStep] = Field(min_length=1)
    common_student_questions: list[CommonStudentQuestion] = Field(default_factory=list)
    diagnostic_questions: list[DiagnosticQuestion] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_problem_integrity(self) -> PreVerifiedProblem:
        if set(self.options.keys()) != EXPECTED_OPTIONS:
            raise ValueError("Problem options must contain exactly keys A, B, C, D.")
        if self.correct_option == self.trap_option:
            raise ValueError("correct_option and trap_option must be distinct.")
        step_ids = [step.step_id for step in self.verified_steps]
        if len(step_ids) != len(set(step_ids)):
            raise ValueError("verified_steps must have unique step_id values.")
        return self


class ProblemBank(BaseModel):
    """Collection of pre-verified problems ready for broadcast."""

    model_config = ConfigDict(extra="forbid")

    version: str = "1.0.0"
    problems: list[PreVerifiedProblem] = Field(min_length=1)
