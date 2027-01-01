"""Pydantic v2 schemas for live chat comments, triage classification, clusters, and queues."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.problem import OptionKey

ChatPlatform = Literal["youtube", "facebook", "mock"]
CommentIntent = Literal[
    "POLL_VOTE",
    "STEP_QUESTION",
    "OFF_TOPIC_MATH",
    "CHITCHAT",
    "TROLL_OR_INJECTION",
    "SPAM",
]
ClusterStatus = Literal["PENDING", "APPROVED", "ANSWERED", "SKIPPED"]


class RawChatComment(BaseModel):
    """Raw viewer comment ingested from YouTube, Facebook, or Mock simulator."""

    model_config = ConfigDict(extra="forbid")

    comment_id: str = Field(min_length=1)
    platform: ChatPlatform = "mock"
    user_id: str = Field(min_length=1)
    author_name: str = Field(min_length=1)
    raw_text: str
    timestamp_ms: int = Field(ge=0)


class TriageClassification(BaseModel):
    """Structured classification & sanitization output from CommentTriage."""

    model_config = ConfigDict(extra="forbid")

    intent: CommentIntent
    is_safe: bool
    vote_option: Optional[OptionKey] = None
    sanitized_question: Optional[str] = None
    safe_username: Optional[str] = None
    rejection_reason: Optional[str] = None
    matched_rule: Optional[str] = None
    extracted_math_expr: Optional[str] = None
    referenced_step_id: Optional[str] = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    social_kind: Optional[str] = None


class TriagedComment(BaseModel):
    """Enriched comment combining raw chat payload with triage decision and latency."""

    model_config = ConfigDict(extra="forbid")

    raw: RawChatComment
    classification: TriageClassification
    triage_latency_ms: float = Field(ge=0.0)


class CommentCluster(BaseModel):
    """Semantic cluster of equivalent viewer questions within a sliding time window."""

    model_config = ConfigDict(extra="forbid")

    cluster_id: str = Field(min_length=1)
    problem_id: str = Field(min_length=1)
    canonical_question: str = Field(min_length=1)
    normalized_signature: str = Field(min_length=1)
    ask_count: int = Field(default=1, ge=1)
    safe_usernames: list[Optional[str]] = Field(default_factory=list, max_length=2)
    comment_ids: list[str] = Field(default_factory=list)
    first_seen_ms: int = Field(ge=0)
    last_seen_ms: int = Field(ge=0)
    priority_score: float = Field(default=1.0, ge=0.0)
    status: ClusterStatus = "PENDING"
    referenced_step_id: Optional[str] = None


class PollStateSnapshot(BaseModel):
    """Real-time deduplicated poll state for options A/B/C/D."""

    model_config = ConfigDict(extra="forbid")

    problem_id: str
    counts: dict[OptionKey, int]
    percentages: dict[OptionKey, float]
    total_votes: int = Field(ge=0)
    remaining_sec: int = Field(ge=0)
    is_locked: bool = False


class ModerationLogEntry(BaseModel):
    """Audit record for blocked troll, profanity, spam, or prompt-injection comments."""

    model_config = ConfigDict(extra="forbid")

    log_id: str
    comment_id: str
    user_id: str
    raw_author_name: str
    raw_text: str
    reason: str
    matched_rule: str
    timestamp_ms: int


class MentorQueueEntry(BaseModel):
    """Escalated off-topic or unverified math question routed to human mentors."""

    model_config = ConfigDict(extra="forbid")

    queue_id: str
    comment_id: str
    problem_id: Optional[str] = None
    raw_question: str
    sanitized_question: Optional[str] = None
    reason: str
    author_ref: str
    status: Literal["OPEN", "RESOLVED"] = "OPEN"
    created_at_ms: int
