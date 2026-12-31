"""Public exports for Core Harness modules (Clock, FSM, Choreographer, Triage, StreamHarness).

`StreamHarness` and `SessionSummary` are resolved lazily via PEP 562 `__getattr__` so importing
`app.core.clock` or `app.core.comment_triage` from `app.agents` never creates a circular import.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from app.core.audio_choreographer import AudioChoreographer, BlockSpec, PlaybackOutcome
from app.core.clock import Clock, RealClock, VirtualClock, VirtualClockDeadlock
from app.core.comment_triage import CommentTriageEngine
from app.core.state_machine import (
    PLAYING_STATES,
    TRANSITIONS,
    InvalidTransitionError,
    ResumePoint,
    StreamDirectorFSM,
    StreamState,
    TransitionRecord,
)

if TYPE_CHECKING:
    from app.core.stream_harness import SessionSummary, StreamHarness

__all__ = [
    "AudioChoreographer",
    "BlockSpec",
    "Clock",
    "CommentTriageEngine",
    "InvalidTransitionError",
    "PLAYING_STATES",
    "PlaybackOutcome",
    "RealClock",
    "ResumePoint",
    "SessionSummary",
    "StreamDirectorFSM",
    "StreamHarness",
    "StreamState",
    "TRANSITIONS",
    "TransitionRecord",
    "VirtualClock",
    "VirtualClockDeadlock",
]


def __getattr__(name: str) -> Any:
    if name in ("StreamHarness", "SessionSummary"):
        from app.core import stream_harness

        return getattr(stream_harness, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
