"""Abstract link between the backend and the /stage player (WebSocket hub in Phase 3)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Optional

from app.schemas.timeline import TimelineBlock
from app.schemas.ws_events import WSEventType

PlaybackFinishedCallback = Callable[[str], None]


class BaseStageSink(ABC):
    """Receives TimelineBlocks and stage events; reports BLOCK_PLAYBACK_FINISHED back."""

    def __init__(self) -> None:
        self._on_finished: Optional[PlaybackFinishedCallback] = None

    def set_playback_finished_callback(self, callback: PlaybackFinishedCallback) -> None:
        self._on_finished = callback

    def _emit_finished(self, block_id: str) -> None:
        if self._on_finished is not None:
            self._on_finished(block_id)

    @abstractmethod
    async def push_block(self, block: TimelineBlock) -> None:
        """Send a TimelineBlock to the stage for immediate playback."""

    @abstractmethod
    async def push_event(self, event: WSEventType, payload: dict[str, Any]) -> None:
        """Send a non-audio event (poll update, FSM state change, mentor queue update...)."""

    @abstractmethod
    async def mute(self) -> None:
        """Stop audio immediately (EMERGENCY MUTE)."""

    @abstractmethod
    async def close(self) -> None:
        """Release resources and cancel background work."""
