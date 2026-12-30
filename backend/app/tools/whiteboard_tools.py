"""Typed function-calling schemas and BoardAction builders for /stage synchronization."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.problem import OptionKey
from app.schemas.timeline import AvatarMood, BoardAction

StepColor = Literal["blue", "emerald", "amber", "rose", "slate"]
HighlightStyle = Literal["pulse_orange", "laser_red", "glow_blue", "box_green"]


class BoardSetProblemArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    problem_id: str = Field(min_length=1)
    statement_latex: str = Field(min_length=1)
    options: dict[OptionKey, str]
    subject: Optional[str] = None


class BoardRenderStepArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    step_id: str = Field(min_length=1)
    latex: str = Field(min_length=1)
    annotation: str = ""
    color: StepColor = "blue"


class BoardHighlightRegionArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_id: str = Field(min_length=1)
    style: HighlightStyle = "pulse_orange"
    label: str = ""


class BoardUpdatePollArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    counts: dict[OptionKey, int]
    total_votes: int = Field(ge=0)
    remaining_sec: int = Field(ge=0)
    reveal_correct: Optional[OptionKey] = None
    trap_option: Optional[OptionKey] = None


class BoardPinCommentClusterArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sanitized_question: str = Field(min_length=1)
    ask_count: int = Field(ge=1)
    safe_usernames: list[Optional[str]] = Field(default_factory=list, max_length=2)


class AvatarSetStateArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mood: AvatarMood


class BoardConversionCtaArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    problem_id: str = Field(min_length=1)
    check_url: str = Field(min_length=1)
    headline: str = Field(min_length=1)
    countdown_sec: int = Field(default=20, ge=5)


def board_set_problem(
    problem_id: str,
    statement_latex: str,
    options: dict[OptionKey, str],
    subject: Optional[str] = None,
    offset_ms: int = 0,
) -> BoardAction:
    args = BoardSetProblemArgs(
        problem_id=problem_id,
        statement_latex=statement_latex,
        options=options,
        subject=subject,
    )
    return BoardAction(offset_ms=offset_ms, tool="board_set_problem", args=args.model_dump())


def board_render_step(
    step_id: str,
    latex: str,
    annotation: str = "",
    color: StepColor = "blue",
    offset_ms: int = 0,
) -> BoardAction:
    args = BoardRenderStepArgs(
        step_id=step_id,
        latex=latex,
        annotation=annotation,
        color=color,
    )
    return BoardAction(offset_ms=offset_ms, tool="board_render_step", args=args.model_dump())


def board_highlight_region(
    target_id: str,
    style: HighlightStyle = "pulse_orange",
    label: str = "",
    offset_ms: int = 0,
) -> BoardAction:
    args = BoardHighlightRegionArgs(target_id=target_id, style=style, label=label)
    return BoardAction(offset_ms=offset_ms, tool="board_highlight_region", args=args.model_dump())


def board_update_poll(
    counts: dict[OptionKey, int],
    total_votes: int,
    remaining_sec: int,
    reveal_correct: Optional[OptionKey] = None,
    trap_option: Optional[OptionKey] = None,
    offset_ms: int = 0,
) -> BoardAction:
    args = BoardUpdatePollArgs(
        counts=counts,
        total_votes=total_votes,
        remaining_sec=remaining_sec,
        reveal_correct=reveal_correct,
        trap_option=trap_option,
    )
    return BoardAction(offset_ms=offset_ms, tool="board_update_poll", args=args.model_dump())


def board_pin_comment_cluster(
    sanitized_question: str,
    ask_count: int,
    safe_usernames: list[Optional[str]],
    offset_ms: int = 0,
) -> BoardAction:
    args = BoardPinCommentClusterArgs(
        sanitized_question=sanitized_question,
        ask_count=ask_count,
        safe_usernames=safe_usernames[:2],
    )
    return BoardAction(
        offset_ms=offset_ms,
        tool="board_pin_comment_cluster",
        args=args.model_dump(),
    )


def board_clear_pin(offset_ms: int = 0) -> BoardAction:
    return BoardAction(offset_ms=offset_ms, tool="board_clear_pin", args={})


def avatar_set_state(mood: AvatarMood, offset_ms: int = 0) -> BoardAction:
    args = AvatarSetStateArgs(mood=mood)
    return BoardAction(offset_ms=offset_ms, tool="avatar_set_state", args=args.model_dump())


def board_show_conversion_cta(
    problem_id: str,
    check_url: str,
    headline: str = "Quét để làm 3 câu vá lỗi này",
    countdown_sec: int = 20,
    offset_ms: int = 0,
) -> BoardAction:
    args = BoardConversionCtaArgs(
        problem_id=problem_id,
        check_url=check_url,
        headline=headline,
        countdown_sec=countdown_sec,
    )
    return BoardAction(
        offset_ms=offset_ms,
        tool="board_show_conversion_cta",
        args=args.model_dump(),
    )


def board_show_fallback(
    message: str = "Đang cập nhật dữ liệu đề bài, các bạn chờ 10 giây nhé!",
    offset_ms: int = 0,
) -> BoardAction:
    return BoardAction(
        offset_ms=offset_ms,
        tool="board_show_fallback",
        args={"message": message},
    )


def get_whiteboard_tool_schemas() -> list[dict[str, Any]]:
    """Export JSON Schema tool declarations for LLM function calling."""
    tool_Specs: list[tuple[str, str, type[BaseModel]]] = [
        (
            "board_set_problem",
            "Display the current math problem statement and A/B/C/D options on the whiteboard.",
            BoardSetProblemArgs,
        ),
        (
            "board_render_step",
            "Progressively reveal a verified LaTeX solution step on the whiteboard.",
            BoardRenderStepArgs,
        ),
        (
            "board_highlight_region",
            "Activate laser pointer and glowing highlight box on a specific region or step.",
            BoardHighlightRegionArgs,
        ),
        (
            "board_update_poll",
            "Update live poll counts, timer, and optional correct/trap answer reveal.",
            BoardUpdatePollArgs,
        ),
        (
            "board_pin_comment_cluster",
            "Pin a sanitized viewer question cluster card onto the stage.",
            BoardPinCommentClusterArgs,
        ),
        (
            "avatar_set_state",
            "Switch the 2D tutor avatar's facial expression and posture mood.",
            AvatarSetStateArgs,
        ),
    ]
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": desc,
                "parameters": model_cls.model_json_schema(),
            },
        }
        for name, desc, model_cls in tool_Specs
    ]
