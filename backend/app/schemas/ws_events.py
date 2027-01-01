"""Pydantic v2 schemas for WebSocket real-time synchronization between Backend, /stage, and /studio."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

WSEventType = Literal[
    "TIMELINE_BLOCK",
    "POLL_UPDATED",
    "FSM_STATE_CHANGED",
    "TELEMETRY_UPDATED",
    "TRIAGE_QUEUE_UPDATED",
    "MENTOR_QUEUE_UPDATED",
    "MODERATION_LOG_ADDED",
    "EMERGENCY_FALLBACK",
    "SESSION_ENDED",
    "BLOCK_PLAYBACK_FINISHED",
    "OPERATOR_COMMAND",
    "ERROR",
    "AUTH",
    "COMMAND_RESULT",
    "STUDIO_SNAPSHOT",
    "STAGE_SNAPSHOT",
    "PLAYBACK_STOPPED",
    "VOICE_PREPARING",
]

OperatorCommandType = Literal[
    "START",
    "PAUSE",
    "RESUME",
    "SKIP_STEP",
    "EMERGENCY_MUTE_FALLBACK",
    "RECOVER_FROM_FALLBACK",
    "APPROVE_CLUSTER",
    "SKIP_CLUSTER",
    "PRIORITIZE_CLUSTER",
    "INJECT_ANNOUNCEMENT",
    "SET_MENTOR_APPROVAL",
    "END_SESSION",
]


class LatencyTelemetry(BaseModel):
    """Real-time 4-stage latency, cost, and audience health metrics displayed on /studio."""

    model_config = ConfigDict(extra="forbid")

    triage_ms: float = Field(default=0.0, ge=0.0)
    sympy_ms: float = Field(default=0.0, ge=0.0)
    llm_ms: float = Field(default=0.0, ge=0.0)
    tts_ms: float = Field(default=0.0, ge=0.0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)
    comments_per_min: float = Field(default=0.0, ge=0.0)
    viewer_count: int = Field(default=0, ge=0)
    dead_air_ms: int = Field(default=0, ge=0)
    prebuffer_ready_count: int = Field(default=0, ge=0)


class OperatorCommandPayload(BaseModel):
    """Control command emitted by an operator from /studio."""

    model_config = ConfigDict(extra="forbid")

    command: OperatorCommandType
    target_id: Optional[str] = None
    text: Optional[str] = None
    enabled: Optional[bool] = None
    request_id: Optional[str] = Field(default=None, max_length=64)  # echoed in COMMAND_RESULT
    problem_ids: Optional[list[str]] = Field(default=None, max_length=200)  # START only, in broadcast order
    stream_mode: Optional[Literal["TRAP_HUNT", "EXAM_WALKTHROUGH"]] = None  # START only


class WSMessage(BaseModel):
    """Canonical WebSocket message envelope."""

    model_config = ConfigDict(extra="forbid")

    event: WSEventType
    timestamp_ms: int = Field(ge=0)
    session_id: str = Field(min_length=1)
    payload: dict[str, Any] = Field(default_factory=dict)
