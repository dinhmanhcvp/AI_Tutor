"""Pydantic v2 schemas for isolated SymPy verification, equation solving, and tool results."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class VerificationResult(BaseModel):
    """Output of verify_math_equivalence executed inside SymPySandboxTool."""

    model_config = ConfigDict(extra="forbid")

    verified: bool
    simplified_diff: str = ""
    error: Optional[str] = None
    elapsed_ms: float = Field(default=0.0, ge=0.0)


class SolveResult(BaseModel):
    """Output of solve_symbolic_equation executed inside SymPySandboxTool."""

    model_config = ConfigDict(extra="forbid")

    solved: bool
    solutions: list[str] = Field(default_factory=list)
    solution_set_str: str = ""
    domain_str: str = "Reals"
    error: Optional[str] = None
    elapsed_ms: float = Field(default=0.0, ge=0.0)


class CustomCheckResult(BaseModel):
    """Output of evaluating a pre-verified SymPy assertion expression."""

    model_config = ConfigDict(extra="forbid")

    verified: bool
    result_str: str = ""
    error: Optional[str] = None
    elapsed_ms: float = Field(default=0.0, ge=0.0)
