"""Abstract interface for LLM providers (Rule #2: Offline-First & Mockable Adapters)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.comment import CommentIntent
from app.schemas.problem import PreVerifiedProblem


class LLMCommentAnalysis(BaseModel):
    """Structured JSON output from fast triage classifier model."""

    model_config = ConfigDict(extra="forbid")

    intent: CommentIntent
    is_safe: bool
    sanitized_question: Optional[str] = None
    extracted_math_expr: Optional[str] = None
    referenced_step_id: Optional[str] = None
    rejection_reason: Optional[str] = None
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)


class LLMGenerationMetrics(BaseModel):
    """Latency and token cost accounting returned alongside LLM responses."""

    model_config = ConfigDict(extra="forbid")

    provider: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    estimated_cost_usd: float = 0.0


class BaseLLMAdapter(ABC):
    """Abstract contract for all LLM backends (Gemini, OpenAI, and Offline Mock)."""

    @abstractmethod
    async def classify_and_sanitize_comment(
        self,
        raw_text: str,
        active_problem: Optional[PreVerifiedProblem] = None,
    ) -> tuple[LLMCommentAnalysis, LLMGenerationMetrics]:
        """Classify viewer intent, detect subtle prompt injection, and rewrite question neutrally."""

    @abstractmethod
    async def generate_tutor_explanation(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.3,
    ) -> tuple[str, LLMGenerationMetrics]:
        """Generate grounded pedagogical explanation strictly from verified symbolic facts."""
