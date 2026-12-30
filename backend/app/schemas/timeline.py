"""Pydantic v2 schemas for Stream Director FSM states, Board actions, and TimelineBlocks."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

StreamMode = Literal["TRAP_HUNT", "EXAM_WALKTHROUGH", "POMODORO_STUDY"]

FSMState = Literal[
    "IDLE",
    "INTRO_HOOK",
    "PRESENT_PROBLEM",
    "COUNTDOWN_POLL",
    "REVEAL_TRAP_AND_STATS",
    "STEP_BY_STEP_SOLUTION",
    "COMMENT_QA_WINDOW",
    "CONVERSION_CTA",
    "TRANSITION_OR_OUTRO",
    "OUTRO_SUMMARY",
    "SAFE_FALLBACK",
]

AvatarMood = Literal["idle", "explaining", "thinking", "surprised", "celebrating"]

BoardToolName = Literal[
    "board_set_problem",
    "board_render_step",
    "board_highlight_region",
    "board_update_poll",
    "board_pin_comment_cluster",
    "board_clear_pin",
    "board_show_conversion_cta",
    "board_show_fallback",
    "avatar_set_state",
]

FORBIDDEN_TTS_CHARS: tuple[str, ...] = ("$", "\\", "^", "{", "}")


class BoardAction(BaseModel):
    """Synchronized visual stage action executed at offset_ms relative to block playback."""

    model_config = ConfigDict(extra="forbid")

    offset_ms: int = Field(default=0, ge=0)
    tool: BoardToolName
    args: dict[str, Any] = Field(default_factory=dict)


class TimelineBlock(BaseModel):
    """Atomic audio-visual broadcast unit pre-buffered by AudioChoreographer."""

    model_config = ConfigDict(extra="forbid")

    block_id: str = Field(min_length=1)
    state: FSMState
    problem_id: Optional[str] = None
    display_text: str
    tts_text: str = Field(min_length=1)
    audio_url: str
    duration_ms: int = Field(gt=0)
    avatar_mood: AvatarMood = "explaining"
    board_actions: list[BoardAction] = Field(default_factory=list)

    @field_validator("tts_text")
    @classmethod
    def forbid_raw_latex_in_tts(cls, value: str) -> str:
        leaked = [ch for ch in FORBIDDEN_TTS_CHARS if ch in value]
        if leaked:
            raise ValueError(
                f"Rule #3 violation: raw LaTeX tokens {leaked} leaked into tts_text: {value!r}"
            )
        return value
