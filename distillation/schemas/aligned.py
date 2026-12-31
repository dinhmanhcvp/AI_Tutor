"""Pydantic v2 schemas for audio-visual aligned chunks and pedagogical segments."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field, field_validator, model_validator

from distillation.schemas.distilled import FSMStateTag
from distillation.schemas.raw import (
    ChatReplayMessage,
    TranscriptSegment,
    validate_source_teacher_id,
)


class AlignedChunk(BaseModel):
    """Temporal window pairing a board keyframe state with spoken transcript and chat."""

    chunk_id: str = Field(min_length=1)
    job_id: str = Field(min_length=1)
    keyframe_id: str = Field(min_length=1)
    window_start_sec: float = Field(ge=0.0)
    window_end_sec: float = Field(ge=0.0)
    keyframe_timestamp_sec: float = Field(ge=0.0)
    full_board_latex: str = ""
    board_latex_lines: list[str] = Field(default_factory=list)
    newly_written_latex: list[str] = Field(default_factory=list)
    transcript_segments: list[TranscriptSegment] = Field(default_factory=list)
    chat_messages: list[ChatReplayMessage] = Field(default_factory=list)
    raw_spoken_text: str = ""
    resolved_text: str = ""
    keep: bool = True
    prune_reason: Optional[str] = None

    @model_validator(mode="after")
    def validate_window_bounds(self) -> AlignedChunk:
        if self.window_end_sec < self.window_start_sec:
            raise ValueError("AlignedChunk.window_end_sec must be >= window_start_sec.")
        return self


class PedagogicalSegment(BaseModel):
    """Clean, deictic-resolved teaching segment classified by StreamDirectorFSM state."""

    segment_id: str = Field(min_length=1)
    chunk_id: str = Field(min_length=1)
    job_id: str = Field(min_length=1)
    source_teacher_id: str
    subject: str = Field(min_length=1)
    topic_tag: str = ""
    fsm_state: FSMStateTag
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(ge=0.0)
    raw_spoken_text: str
    resolved_text: str
    full_board_latex: str = ""
    newly_written_latex: list[str] = Field(default_factory=list)
    question_asked: bool = False
    post_question_pause_sec: Optional[float] = Field(default=None, ge=0.0)

    @field_validator("source_teacher_id")
    @classmethod
    def check_teacher_id(cls, value: str) -> str:
        return validate_source_teacher_id(value)

    @model_validator(mode="after")
    def validate_segment_bounds(self) -> PedagogicalSegment:
        if self.end_sec < self.start_sec:
            raise ValueError("PedagogicalSegment.end_sec must be >= start_sec.")
        return self
