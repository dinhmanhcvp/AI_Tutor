"""Stream Director finite state machine (MASTER_ARCHITECTURE section 3.1, Loop 2).

The FSM is pure and synchronous: it owns the explicit transition table, the resume point used by
EMERGENCY_FALLBACK, and the operator control flags (pause, skip, announcements). The asynchronous
harness reads these flags at every break point (between two TimelineBlocks) and drives I/O.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Optional, get_args

from app.schemas.timeline import FSMState
from app.schemas.ws_events import OperatorCommandPayload

MAX_ANNOUNCEMENT_CHARS = 300


class StreamState(str, Enum):
    """The 10 broadcast states of the spec plus OUTRO_SUMMARY."""

    IDLE = "IDLE"
    INTRO_HOOK = "INTRO_HOOK"
    PRESENT_PROBLEM = "PRESENT_PROBLEM"
    COUNTDOWN_POLL = "COUNTDOWN_POLL"
    REVEAL_TRAP_AND_STATS = "REVEAL_TRAP_AND_STATS"
    STEP_BY_STEP_SOLUTION = "STEP_BY_STEP_SOLUTION"
    COMMENT_QA_WINDOW = "COMMENT_QA_WINDOW"
    CONVERSION_CTA = "CONVERSION_CTA"
    TRANSITION_OR_OUTRO = "TRANSITION_OR_OUTRO"
    OUTRO_SUMMARY = "OUTRO_SUMMARY"
    SAFE_FALLBACK = "SAFE_FALLBACK"


if {s.value for s in StreamState} != set(get_args(FSMState)):
    raise RuntimeError("StreamState enum diverged from schemas.timeline.FSMState")

S = StreamState

# States in which audio/visual content is on air; EMERGENCY_FALLBACK is allowed from all of them.
PLAYING_STATES: frozenset[StreamState] = frozenset(
    {
        S.INTRO_HOOK,
        S.PRESENT_PROBLEM,
        S.COUNTDOWN_POLL,
        S.REVEAL_TRAP_AND_STATS,
        S.STEP_BY_STEP_SOLUTION,
        S.COMMENT_QA_WINDOW,
        S.CONVERSION_CTA,
        S.TRANSITION_OR_OUTRO,
        S.OUTRO_SUMMARY,
    }
)

# Explicit normal-flow transition table. SAFE_FALLBACK edges are handled by
# `emergency_fallback()` / `recover()` so that recovery can only return to the saved resume point.
TRANSITIONS: dict[StreamState, frozenset[StreamState]] = {
    S.IDLE: frozenset({S.INTRO_HOOK}),
    S.INTRO_HOOK: frozenset({S.PRESENT_PROBLEM}),
    S.PRESENT_PROBLEM: frozenset({S.COUNTDOWN_POLL}),
    S.COUNTDOWN_POLL: frozenset({S.REVEAL_TRAP_AND_STATS}),
    S.REVEAL_TRAP_AND_STATS: frozenset({S.STEP_BY_STEP_SOLUTION}),
    S.STEP_BY_STEP_SOLUTION: frozenset({S.COMMENT_QA_WINDOW}),
    S.COMMENT_QA_WINDOW: frozenset({S.CONVERSION_CTA}),
    S.CONVERSION_CTA: frozenset({S.TRANSITION_OR_OUTRO}),
    S.TRANSITION_OR_OUTRO: frozenset({S.PRESENT_PROBLEM, S.OUTRO_SUMMARY}),
    S.OUTRO_SUMMARY: frozenset({S.IDLE}),
    S.SAFE_FALLBACK: frozenset(),
}

# Nominal duration bounds in seconds (spec 3.1); used for pacing checks and telemetry.
STATE_DURATION_BOUNDS_SEC: dict[StreamState, tuple[int, int]] = {
    S.INTRO_HOOK: (15, 20),
    S.PRESENT_PROBLEM: (20, 30),
    S.COUNTDOWN_POLL: (45, 60),
    S.REVEAL_TRAP_AND_STATS: (20, 30),
    S.STEP_BY_STEP_SOLUTION: (60, 120),
    S.COMMENT_QA_WINDOW: (30, 45),
    S.CONVERSION_CTA: (15, 20),
}


class InvalidTransitionError(RuntimeError):
    """Raised for any transition or control action not allowed from the current state."""


@dataclass(frozen=True)
class TransitionRecord:
    from_state: StreamState
    to_state: StreamState
    trigger: str
    at_ms: int
    problem_index: int


@dataclass(frozen=True)
class ResumePoint:
    state: StreamState
    problem_index: int
    cursor: int
    reason: str
    operator_initiated: bool


class StreamDirectorFSM:
    """Explicit-table FSM with emergency fallback / exact resume and operator controls."""

    def __init__(
        self,
        total_problems: int,
        now_ms: Callable[[], int] = lambda: 0,
        skip_poll: bool = False,  # EXAM_WALKTHROUGH: statement goes straight to the solution
    ) -> None:
        if total_problems < 1:
            raise ValueError("total_problems must be >= 1")
        self.total_problems = total_problems
        self.skip_poll = skip_poll
        self._now_ms = now_ms
        self.state: StreamState = S.IDLE
        self.problem_index: int = 0
        # Position inside the current state (block index or elapsed poll seconds). Harness-owned.
        self.cursor: int = 0
        self.history: list[TransitionRecord] = []
        self.resume_point: Optional[ResumePoint] = None
        self.session_finished: bool = False
        self._pause_requested = False
        self.is_paused = False
        self._skip_requested = False
        self._announcements: deque[str] = deque()
        self._listeners: list[Callable[[TransitionRecord], None]] = []

    # ------------------------------------------------------------------ observers
    def add_listener(self, listener: Callable[[TransitionRecord], None]) -> None:
        self._listeners.append(listener)

    def _record(self, to_state: StreamState, trigger: str) -> TransitionRecord:
        rec = TransitionRecord(
            from_state=self.state,
            to_state=to_state,
            trigger=trigger,
            at_ms=self._now_ms(),
            problem_index=self.problem_index,
        )
        self.state = to_state
        self.history.append(rec)
        for listener in self._listeners:
            listener(rec)
        return rec

    # ------------------------------------------------------------------ normal flow
    @property
    def is_playing(self) -> bool:
        return self.state in PLAYING_STATES

    @property
    def has_more_problems(self) -> bool:
        return self.problem_index + 1 < self.total_problems

    def can_transition(self, to_state: StreamState) -> bool:
        if self.skip_poll and self.state == S.PRESENT_PROBLEM:
            return to_state == S.STEP_BY_STEP_SOLUTION
        return to_state in TRANSITIONS[self.state]

    def transition(self, to_state: StreamState, trigger: str = "advance") -> TransitionRecord:
        if self.session_finished:
            raise InvalidTransitionError("session already finished")
        if self.is_paused:
            raise InvalidTransitionError("cannot transition while paused; call resume() first")
        if not self.can_transition(to_state):
            raise InvalidTransitionError(f"{self.state.value} -> {to_state.value} is not allowed")
        if self.state == S.TRANSITION_OR_OUTRO and to_state == S.PRESENT_PROBLEM:
            if not self.has_more_problems:
                raise InvalidTransitionError("no remaining problem: must go to OUTRO_SUMMARY")
            self.problem_index += 1
        if self.state == S.TRANSITION_OR_OUTRO and to_state == S.OUTRO_SUMMARY and self.has_more_problems:
            raise InvalidTransitionError("problems remain: OUTRO_SUMMARY not allowed yet")
        self.cursor = 0
        self._skip_requested = False
        rec = self._record(to_state, trigger)
        if to_state == S.IDLE:
            self.session_finished = True
        return rec

    def next_state(self) -> StreamState:
        """Default successor in the broadcast flow."""
        if self.state == S.SAFE_FALLBACK:
            raise InvalidTransitionError("SAFE_FALLBACK only leaves through recover()")
        if self.state == S.TRANSITION_OR_OUTRO:
            return S.PRESENT_PROBLEM if self.has_more_problems else S.OUTRO_SUMMARY
        if self.skip_poll and self.state == S.PRESENT_PROBLEM:
            return S.STEP_BY_STEP_SOLUTION
        options = TRANSITIONS[self.state]
        if len(options) != 1:
            raise InvalidTransitionError(f"ambiguous successor from {self.state.value}")
        return next(iter(options))

    def start(self) -> TransitionRecord:
        if self.state != S.IDLE or self.history:
            raise InvalidTransitionError("start() is only valid once, from IDLE")
        return self.transition(S.INTRO_HOOK, trigger="start")

    def advance(self, trigger: str = "advance") -> TransitionRecord:
        return self.transition(self.next_state(), trigger=trigger)

    # ------------------------------------------------------------------ emergency fallback
    def emergency_fallback(self, reason: str, operator_initiated: bool = True) -> TransitionRecord:
        if self.state not in PLAYING_STATES:
            raise InvalidTransitionError(f"EMERGENCY_FALLBACK not allowed from {self.state.value}")
        self.resume_point = ResumePoint(
            state=self.state,
            problem_index=self.problem_index,
            cursor=self.cursor,
            reason=reason,
            operator_initiated=operator_initiated,
        )
        self._pause_requested = False
        self.is_paused = False
        return self._record(S.SAFE_FALLBACK, trigger=f"emergency:{reason}")

    def recover(self) -> TransitionRecord:
        if self.state != S.SAFE_FALLBACK or self.resume_point is None:
            raise InvalidTransitionError("recover() requires SAFE_FALLBACK with a saved resume point")
        point = self.resume_point
        self.resume_point = None
        self.problem_index = point.problem_index
        self.cursor = point.cursor
        return self._record(point.state, trigger="recover")

    # ------------------------------------------------------------------ pause / resume / skip
    def request_pause(self) -> None:
        """Pause takes effect at the next break point (after the sentence on air)."""
        if self.state not in PLAYING_STATES:
            raise InvalidTransitionError(f"PAUSE not allowed in {self.state.value}")
        if self.is_paused:
            raise InvalidTransitionError("already paused")
        self._pause_requested = True

    @property
    def pause_requested(self) -> bool:
        return self._pause_requested

    def apply_pending_pause(self) -> bool:
        """Called by the harness at a break point; returns True when the stream is now paused."""
        if self._pause_requested and self.state in PLAYING_STATES:
            self._pause_requested = False
            self.is_paused = True
        return self.is_paused

    def resume(self) -> None:
        if self.is_paused:
            self.is_paused = False
            return
        if self._pause_requested:
            self._pause_requested = False
            return
        raise InvalidTransitionError("RESUME without PAUSE")

    def request_skip(self) -> None:
        if self.state not in PLAYING_STATES:
            raise InvalidTransitionError(f"SKIP not allowed in {self.state.value}")
        self._skip_requested = True

    def consume_skip(self) -> bool:
        requested = self._skip_requested
        self._skip_requested = False
        return requested

    # ------------------------------------------------------------------ announcements
    def inject_announcement(self, text: str) -> None:
        cleaned = " ".join(text.split())
        if not cleaned:
            raise ValueError("announcement text is empty")
        if len(cleaned) > MAX_ANNOUNCEMENT_CHARS:
            raise ValueError(f"announcement exceeds {MAX_ANNOUNCEMENT_CHARS} characters")
        if self.session_finished:
            raise InvalidTransitionError("session already finished")
        self._announcements.append(cleaned)

    def pop_announcement(self) -> Optional[str]:
        """Return the next queued announcement when at a break point of a playing state."""
        if self.state not in PLAYING_STATES or not self._announcements:
            return None
        return self._announcements.popleft()

    @property
    def pending_announcements(self) -> int:
        return len(self._announcements)

    def apply_operator_command(self, cmd: OperatorCommandPayload) -> Optional[TransitionRecord]:
        """Dispatch a validated /studio OperatorCommandPayload onto the FSM."""
        action = cmd.command
        if action == "START":
            return self.start()
        if action == "PAUSE":
            self.request_pause()
            return None
        if action == "RESUME":
            self.resume()
            return None
        if action == "SKIP_STEP":
            self.request_skip()
            return None
        if action == "EMERGENCY_MUTE_FALLBACK":
            return self.emergency_fallback(reason=cmd.text or "operator_kill_switch", operator_initiated=True)
        if action == "RECOVER_FROM_FALLBACK":
            return self.recover()
        if action == "INJECT_ANNOUNCEMENT":
            self.inject_announcement(cmd.text or "")
            return None
        raise InvalidTransitionError(f"command {action} is not handled directly by StreamDirectorFSM")
