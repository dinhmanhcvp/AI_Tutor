"""Abstract live chat ingestion adapter (Rule #2 & CONTEXT.md Rule #8: Offline-First & Mockable)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

from app.schemas.comment import ChatPlatform, RawChatComment
from app.schemas.problem import PreVerifiedProblem


class BaseChatAdapter(ABC):
    """Contract for YouTube Live Chat, Facebook Live Comments (Phase 4), and MockChatSimulator."""

    platform: ChatPlatform = "mock"

    def __init__(self) -> None:
        self._active_problem: Optional[PreVerifiedProblem] = None
        self._poll_open: bool = False

    def set_problem_context(
        self,
        problem: Optional[PreVerifiedProblem],
        poll_open: bool = False,
    ) -> None:
        """Inform the adapter of the on-air problem context (used by offline simulators)."""
        self._active_problem = problem
        self._poll_open = poll_open

    @abstractmethod
    async def start(self) -> None:
        """Open connection or start background comment stream."""

    @abstractmethod
    async def stop(self) -> None:
        """Stop background polling/tasks cleanly and release resources."""

    @abstractmethod
    async def fetch_new_comments(self, max_items: int = 100) -> list[RawChatComment]:
        """Drain up to `max_items` newly arrived raw comments since the previous fetch."""
