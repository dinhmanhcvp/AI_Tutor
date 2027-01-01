"""Abstract interface for LLM providers (Rule #2: Offline-First & Mockable Adapters)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from typing import Callable, Optional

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


class LLMBudget:
    """Provider-call budget: sliding minute plus session cap. Generation keeps a reserved share."""

    def __init__(self, now_ms: Callable[[], int], per_minute: int = 10, per_session: int = 200) -> None:
        self._now_ms = now_ms
        self.per_minute, self.per_session = per_minute, per_session
        self.used = 0
        self._recent: deque[int] = deque()

    def take(self, *, generation: bool) -> bool:
        """Reserve one call; False means the caller must do without the LLM."""
        now = self._now_ms()
        while self._recent and now - self._recent[0] >= 60_000:
            self._recent.popleft()
        minute, session = self.per_minute, self.per_session
        if not generation:
            minute, session = minute - minute * 2 // 5, session - session // 5
        if len(self._recent) >= minute or self.used >= session:
            return False
        self._recent.append(now)
        self.used += 1
        return True


class BaseLLMAdapter(ABC):
    """Abstract contract for all LLM backends (Gemini, OpenAI, and Offline Mock)."""

    @abstractmethod
    async def classify_and_sanitize_comment(
        self,
        raw_text: str,
        active_problem: Optional[PreVerifiedProblem] = None,
    ) -> tuple[LLMCommentAnalysis, LLMGenerationMetrics]:
        """Classify viewer intent, detect subtle prompt injection, and rewrite question neutrally."""

    # How many comments one provider call can classify; adapters that batch raise it.
    batch_size: int = 1

    async def classify_batch(
        self,
        raw_texts: list[str],
        active_problem: Optional[PreVerifiedProblem] = None,
    ) -> list[Optional[LLMCommentAnalysis]]:
        """One result per input, in order; None means that comment was not classified."""
        return [
            (await self.classify_and_sanitize_comment(raw_text=text, active_problem=active_problem))[0]
            for text in raw_texts
        ]

    @abstractmethod
    async def generate_tutor_explanation(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.3,
    ) -> tuple[str, LLMGenerationMetrics]:
        """Generate grounded pedagogical explanation strictly from verified symbolic facts."""
