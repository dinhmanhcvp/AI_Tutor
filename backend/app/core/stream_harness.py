"""Dual-Loop Asyncio Livestream Harness (MASTER_ARCHITECTURE 3.1 & tasks/core-p2.md item 6).

Runs two concurrent asyncio loops over a shared injectable `Clock`:
- Loop 1 (`_ingestion_loop`): polls `BaseChatAdapter` every 2-3s, runs `CommentTriageEngine`
  (poll vote deduplication, troll/injection shield -> SQLite `moderation_log`, 90s clustering),
  and routes off-topic questions through `VerifierAgent` (-> SQLite `mentor_queue` if unverified).
- Loop 2 (`_director_loop`): drives `StreamDirectorFSM` across all problems using
  `VerifierAgent`, `TutorPersonaAgent`, and `AudioChoreographer` (lookahead pre-buffer), honoring
  `PAUSE`/`RESUME` (after current sentence), `SKIP`, `INJECT_ANNOUNCEMENT` (at next break point),
  and `EMERGENCY_FALLBACK` + `recover()` (returning to exact state, problem, and step cursor).
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

from app.adapters.chat.base import BaseChatAdapter
from app.adapters.llm.base import LLMBudget
from app.adapters.stage.base import BaseStageSink
from app.adapters.tts.base import BaseTTSAdapter
from app.agents.tutor_persona_agent import (
    MENTOR_ESCALATION_TEXT,
    SanitizedQuestion,
    TutorAnswerResult,
    TutorPersonaAgent,
)
from app.agents.verifier_agent import VerifierAgent, VerifierVerdict
from app.core.audio_choreographer import (
    DEFAULT_FALLBACK_SPEECH,
    FILLER_LINES,
    AudioChoreographer,
    BlockSpec,
    PlaybackOutcome,
)
from app.core.chat_host import Candidate, ChatHost, short_point
from app.core.clock import Clock
from app.core.comment_triage import CommentTriageEngine
from app.core.state_machine import StreamDirectorFSM, StreamState, TransitionRecord
from app.schemas.comment import (
    CommentCluster,
    PollStateSnapshot,
    RawChatComment,
    TriageClassification,
    TriagedComment,
)
from app.schemas.problem import PreVerifiedProblem
from app.schemas.ws_events import LatencyTelemetry, OperatorCommandPayload


@dataclass
class SessionSummary:
    """End-of-session audit & telemetry snapshot."""

    session_id: str
    problems_completed: int
    virtual_elapsed_sec: float
    wall_elapsed_sec: float
    transitions: list[TransitionRecord]
    blocks_played: int
    announcements_played: int
    tts_fallbacks: int
    watchdog_timeouts: int
    ignored_finished_events: int
    max_silence_ms: int
    total_dead_air_ms: int
    total_comments_ingested: int
    intent_counts: dict[str, int] = field(default_factory=dict)
    poll_snapshots: dict[str, PollStateSnapshot] = field(default_factory=dict)
    clusters_answered: int = 0
    clusters_escalated: int = 0
    sqlite_mentor_queue_count: int = 0
    sqlite_moderation_log_count: int = 0
    # Comments the host picked up, and how each one ended
    chat_read: int = 0
    chat_answered: int = 0
    chat_deferred: int = 0
    chat_cancelled: int = 0


_LOGGER = logging.getLogger(__name__)

MAX_ANSWERS_PER_QA_WINDOW = 2
MAX_PENDING_OFF_TOPIC = 10
# Longest the QA window waits for a prepared answer; stays under the 3s silence rule with TTS on top.
QA_ANSWER_WAIT_SEC = 2.0
# A passing answer longer than this (about 12 seconds of speech) waits for the QA window.
MAX_GLANCE_ANSWER_CHARS = 220
MIN_COUNTDOWN_SEC_FOR_CHAT = 15


class StreamHarness:
    """Coordinates Loop 1 (Ingestion & Triage) and Loop 2 (Stream Director FSM) concurrently."""

    def __init__(
        self,
        problems: Sequence[PreVerifiedProblem],
        clock: Clock,
        chat_adapter: BaseChatAdapter,
        tts_adapter: BaseTTSAdapter,
        stage_sink: BaseStageSink,
        triage_engine: CommentTriageEngine,
        verifier_agent: VerifierAgent,
        tutor_agent: TutorPersonaAgent,
        *,
        choreographer: Optional[AudioChoreographer] = None,
        poll_duration_sec: int = 45,
        triage_interval_sec: float = 2.5,
        mentor_approval_required: bool = False,
        allow_off_topic_solve: bool = False,
        stream_mode: str = "TRAP_HUNT",
        session_id: Optional[str] = None,
        on_state_change: Optional[Callable[[TransitionRecord], None]] = None,
        llm_calls_per_minute: int = 10,
        llm_calls_per_session: int = 200,
        on_comment_triaged: Optional[Callable[[RawChatComment, TriageClassification], None]] = None,
    ) -> None:
        if not problems:
            raise ValueError("StreamHarness requires at least 1 PreVerifiedProblem")
        if stream_mode not in ("TRAP_HUNT", "EXAM_WALKTHROUGH"):
            raise NotImplementedError(f"stream_mode {stream_mode} is not implemented yet")
        self.stream_mode = stream_mode
        self._walkthrough = stream_mode == "EXAM_WALKTHROUGH"
        self.problems = list(problems)
        self.clock = clock
        self.chat_adapter = chat_adapter
        self.tts_adapter = tts_adapter
        self.stage_sink = stage_sink
        self.triage_engine = triage_engine
        self.verifier_agent = verifier_agent
        self.tutor_agent = tutor_agent
        self.poll_duration_sec = poll_duration_sec
        self.triage_interval_sec = triage_interval_sec
        self.mentor_approval_required = mentor_approval_required
        self.allow_off_topic_solve = allow_off_topic_solve
        self.session_id = session_id or f"sess_{uuid.uuid4().hex[:8]}"
        self.on_comment_triaged = on_comment_triaged

        # One budget for classification and narration: they hit the same provider quota.
        budget = LLMBudget(clock.now_ms, llm_calls_per_minute, llm_calls_per_session)
        self.triage_engine.llm_budget = self.tutor_agent.llm_budget = budget

        # Q&A answers prepared in the background, and the verdicts behind them (one verify per cluster)
        self._prepared: dict[str, asyncio.Task[TutorAnswerResult]] = {}
        self._verdicts: dict[str, VerifierVerdict] = {}
        self._skip_seq = 0
        self._ingestion_failing = False

        self.fsm = StreamDirectorFSM(
            total_problems=len(self.problems), now_ms=self.clock.now_ms, skip_poll=self._walkthrough
        )
        if on_state_change is not None:
            self.fsm.add_listener(on_state_change)
        self.fsm.add_listener(self._schedule_state_ws_event)

        self.choreographer = choreographer or AudioChoreographer(
            clock=self.clock,
            tts_adapter=self.tts_adapter,
            stage_sink=self.stage_sink,
            prebuffer_size=2,
        )

        # Wire real-time SQLite callbacks to stage/studio WS events if not already bound
        if self.triage_engine.on_mentor_enqueued is None:
            self.triage_engine.on_mentor_enqueued = lambda entry: self._fire_ws_event(
                "MENTOR_QUEUE_UPDATED", entry.model_dump()
            )
        if self.triage_engine.on_moderation_logged is None:
            self.triage_engine.on_moderation_logged = lambda entry: self._fire_ws_event(
                "MODERATION_LOG_ADDED", entry.model_dump()
            )

        self._stop_event = asyncio.Event()
        self._resume_event = asyncio.Event()
        self._resume_event.set()
        self._recovered_event = asyncio.Event()
        self._recovered_event.set()
        self._poll_wake_event = asyncio.Event()

        self._bg_event_tasks: set[asyncio.Task[None]] = set()
        self._ingestion_task: Optional[asyncio.Task[None]] = None
        self._director_task: Optional[asyncio.Task[None]] = None

        self._initialized_problem_ids: set[str] = set()
        self._end_requested = False
        self._announcement_seq = 0

        # Session counters
        self.total_comments_ingested = 0
        self.intent_counts: Counter[str] = Counter()
        self.poll_snapshots: dict[str, PollStateSnapshot] = {}
        self.clusters_answered = 0
        self.clusters_escalated = 0
        self.announcements_played = 0
        self.problems_completed = 0
        self.last_triage_ms: float = 0.0
        self._seen_authors: set[str] = set()

        self.chat_host = ChatHost()
        self._held_clusters: set[str] = set()
        self._explained_clusters: set[str] = set()  # answered on air, not just passed to the mentor
        self._reminded_clusters: set[str] = set()
        self._chat_seq = 0

        # Off-topic questions: solved answers waiting for a QA window, and the once-per-problem deferral line
        self._off_topic_solved: list[tuple[CommentCluster, VerifierVerdict]] = []
        self._off_topic_unsolved: Optional[tuple[CommentCluster, VerifierVerdict]] = None
        self._deferred_problem_ids: set[str] = set()

    @property
    def current_problem(self) -> PreVerifiedProblem:
        return self.problems[self.fsm.problem_index]

    # ------------------------------------------------------------------ operator controls
    def pause(self) -> None:
        """Request pause at the next sentence break point (or immediately during silent poll countdown)."""
        self.fsm.request_pause()
        if self.fsm.state == StreamState.COUNTDOWN_POLL and self.choreographer.active_block is None:
            self._poll_wake_event.set()

    def resume(self) -> None:
        """Resume broadcast from a paused state or cancel a pending pause."""
        self.fsm.resume()
        self._resume_event.set()

    async def skip(self) -> None:
        """Skip remaining blocks/countdown of the active state and advance immediately."""
        self._skip_seq += 1
        self._cancel_prepared()
        self.fsm.request_skip()
        self._poll_wake_event.set()
        if (block := self.choreographer.active_block) is not None:  # the stage must go quiet now
            await self.stage_sink.push_event("PLAYBACK_STOPPED", {"block_id": block.block_id})
        await self.choreographer.abort_current_and_clear(mute_stage=False)

    def inject_announcement(self, text: str) -> None:
        """Queue a short operator announcement to be spoken at the next break point."""
        self.fsm.inject_announcement(text)

    async def trigger_emergency_fallback(
        self,
        reason: str = "operator_kill_switch",
        operator_initiated: bool = True,
    ) -> TransitionRecord:
        """Immediately mute stage, enter SAFE_FALLBACK saving exact cursor, and show fallback card."""
        rec = self.fsm.emergency_fallback(reason=reason, operator_initiated=operator_initiated)
        self._cancel_prepared()
        self._recovered_event.clear()
        self._resume_event.set()
        self._poll_wake_event.set()
        await self.choreographer.abort_current_and_clear(mute_stage=True)
        fb_block = await self.choreographer.play_prebuilt_fallback(
            block_id=f"blk_emergency_{len(self.fsm.history)}",
            problem_id=self.current_problem.problem_id,
        )
        await self.stage_sink.push_event(
            "EMERGENCY_FALLBACK",
            {"reason": reason, "block_id": fb_block.block_id},
        )
        return rec

    async def recover_from_fallback(self) -> TransitionRecord:
        """Exit SAFE_FALLBACK back to the exact `(state, problem_index, cursor)` saved earlier."""
        rec = self.fsm.recover()
        self.choreographer.reset_silence_anchor()
        self._recovered_event.set()
        return rec

    async def request_end_session(self) -> None:
        """Gracefully stop both loops and close the session."""
        self._end_requested = True
        self._cancel_prepared()
        self._stop_event.set()
        self._resume_event.set()
        self._recovered_event.set()
        self._poll_wake_event.set()
        await self.choreographer.abort_current_and_clear(mute_stage=False)

    async def handle_operator_command(self, payload: OperatorCommandPayload) -> None:
        """Execute any `/studio` OperatorCommandPayload."""
        cmd = payload.command
        if cmd == "PAUSE":
            self.pause()
        elif cmd == "RESUME":
            self.resume()
        elif cmd == "SKIP_STEP":
            await self.skip()
        elif cmd == "EMERGENCY_MUTE_FALLBACK":
            await self.trigger_emergency_fallback(reason=payload.text or "operator_kill_switch")
        elif cmd == "RECOVER_FROM_FALLBACK":
            await self.recover_from_fallback()
        elif cmd == "INJECT_ANNOUNCEMENT":
            self.inject_announcement(payload.text or "")
        elif cmd in ("APPROVE_CLUSTER", "SKIP_CLUSTER", "PRIORITIZE_CLUSTER") and payload.target_id:
            status = "SKIPPED" if cmd == "SKIP_CLUSTER" else "APPROVED"
            if self.triage_engine.update_cluster_status(
                payload.target_id, status, boost_priority=cmd == "PRIORITIZE_CLUSTER"
            ) is None:
                raise ValueError("Câu hỏi này không còn trong danh sách.")
        elif cmd == "SET_MENTOR_APPROVAL" and payload.enabled is not None:
            self.mentor_approval_required = payload.enabled
        elif cmd == "END_SESSION":
            await self.request_end_session()

    async def fixed_sentences(self) -> list[str]:
        """Every sentence known before the show, for a voice adapter that reads ahead."""
        agent, total, split = self.tutor_agent, len(self.problems), self.tts_adapter.sentences
        # Two different polls: a sentence found in both versions holds no live number.
        polls = [
            PollStateSnapshot(
                problem_id="any", counts=dict.fromkeys("ABCD", n), percentages=dict.fromkeys("ABCD", 25.0 * n),
                total_votes=4 * n, remaining_sec=0,
            )
            for n in (0, 1)
        ]
        versions = []
        for poll in polls:
            specs = agent.build_intro_blocks(total, walkthrough=self._walkthrough)
            for number, problem in enumerate(self.problems, start=1):
                specs += agent.build_present_problem_blocks(problem, number, total)
                if not self._walkthrough:
                    specs += [agent.build_poll_nudge_block(problem, mark, poll) for mark in (20, 40)]
                    specs += agent.build_reveal_trap_blocks(problem, poll)
                for idx, step in enumerate(problem.verified_steps):
                    verdict = await self.verifier_agent.verify_problem_step(problem, step)
                    if verdict.sympy_verified:  # otherwise the show never says it
                        specs.append(agent.build_step_solution_block(problem, step, verdict, idx))
                specs += agent.build_conversion_cta_blocks(problem)
                if number < total:
                    specs.append(agent.build_transition_block(number + 1, total))
            specs += agent.build_outro_summary_blocks(total, poll.total_votes, walkthrough=self._walkthrough)
            versions.append([s for spec in specs for s in split(spec.speech_text or spec.display_text)])
        live = set(versions[0]) ^ set(versions[1])
        lines = [s for text in (*FILLER_LINES, DEFAULT_FALLBACK_SPEECH, MENTOR_ESCALATION_TEXT) for s in split(text)]
        return list(dict.fromkeys(lines + [s for s in versions[0] if s not in live]))

    async def _read_ahead(self, text: str) -> None:
        try:
            await self.tts_adapter.prewarm(self.tts_adapter.sentences(text))
        except Exception as exc:  # noqa: BLE001 - the block itself will try again on air
            _LOGGER.warning("reading ahead failed: %s", type(exc).__name__)

    # ------------------------------------------------------------------ main dual-loop runner
    async def run(self) -> SessionSummary:
        """Run Loop 1 and Loop 2 concurrently until all problems complete, then cancel cleanly."""
        start_virtual_ms = self.clock.now_ms()
        start_wall = time.perf_counter()

        await self.chat_adapter.start()
        self._ingestion_task = asyncio.create_task(self._ingestion_loop(), name="tutor-ingestion-loop")
        self._director_task = asyncio.create_task(self._director_loop(), name="tutor-director-loop")

        try:
            await self._director_task
            # Final drain of any buffered comments that arrived during OUTRO_SUMMARY
            await self._ingest_safely()
        finally:
            self._stop_event.set()
            self._resume_event.set()
            self._recovered_event.set()
            self._poll_wake_event.set()

            await self.chat_adapter.stop()

            prepared = list(self._prepared.values())
            self._cancel_prepared()
            await asyncio.gather(*prepared, return_exceptions=True)

            loop_tasks = [
                t for t in (self._ingestion_task, self._director_task) if t is not None and not t.done()
            ]
            for task in loop_tasks:
                task.cancel()
            if loop_tasks:
                await asyncio.gather(*loop_tasks, return_exceptions=True)

            await self.choreographer.close()
            await self.stage_sink.close()

            bg_events = list(self._bg_event_tasks)
            for task in bg_events:
                if not task.done():
                    task.cancel()
            if bg_events:
                await asyncio.gather(*bg_events, return_exceptions=True)
            self._bg_event_tasks.clear()

        self.chat_host.finalize()
        virtual_sec = max(0.0, (self.clock.now_ms() - start_virtual_ms) / 1000.0)
        wall_sec = round(time.perf_counter() - start_wall, 4)
        mentor_cnt, mod_cnt = self._query_sqlite_counts()

        return SessionSummary(
            session_id=self.session_id,
            problems_completed=self.problems_completed,
            virtual_elapsed_sec=round(virtual_sec, 3),
            wall_elapsed_sec=wall_sec,
            transitions=list(self.fsm.history),
            blocks_played=len(self.choreographer.history),
            announcements_played=self.announcements_played,
            tts_fallbacks=self.choreographer.fallback_count,
            watchdog_timeouts=self.choreographer.watchdog_timeouts,
            ignored_finished_events=self.choreographer.ignored_finished_events,
            max_silence_ms=self.choreographer.max_silence_ms,
            total_dead_air_ms=self.choreographer.total_dead_air_ms,
            total_comments_ingested=self.total_comments_ingested,
            intent_counts=dict(self.intent_counts),
            poll_snapshots=dict(self.poll_snapshots),
            clusters_answered=self.clusters_answered,
            clusters_escalated=self.clusters_escalated,
            sqlite_mentor_queue_count=mentor_cnt,
            sqlite_moderation_log_count=mod_cnt,
            **self.chat_host.counts(),
        )

    # ------------------------------------------------------------------ Loop 1: Ingestion & Triage
    async def _ingestion_loop(self) -> None:
        while not self._stop_event.is_set():
            await self._ingest_safely()
            try:
                await self.clock.wait_for(self._stop_event.wait(), timeout=self.triage_interval_sec)
            except asyncio.TimeoutError:
                continue

    async def _ingest_safely(self) -> None:
        """A failed round (chat, database, stage) is logged and retried on the next tick."""
        try:
            await self._ingest_once()
            self._ingestion_failing = False
        except Exception as exc:  # noqa: BLE001 - CancelledError is not caught
            _LOGGER.exception("ingestion round failed")
            if not self._ingestion_failing:  # tell the studio once per outage
                self._ingestion_failing = True
                reason = f"Đọc bình luận đang lỗi ({type(exc).__name__}), sẽ thử lại."
                self._fire_ws_event("ERROR", {"reason": reason})

    async def _ingest_once(self) -> None:
        batch = await self.chat_adapter.fetch_new_comments(max_items=200)
        if not batch:
            return
        active_problem = (
            self.current_problem
            if self.fsm.state not in (StreamState.IDLE, StreamState.INTRO_HOOK, StreamState.OUTRO_SUMMARY)
            else None
        )
        poll_open = self.fsm.state == StreamState.COUNTDOWN_POLL
        triaged = await self.triage_engine.triage_batch(
            batch,
            active_problem=active_problem,
            poll_accepting_votes=poll_open,
        )
        if self.on_comment_triaged is not None:
            for item in triaged:
                try:
                    self.on_comment_triaged(item.raw, item.classification)
                except Exception:  # noqa: BLE001 - an observer must not affect the broadcast
                    _LOGGER.exception("on_comment_triaged failed")
        self.total_comments_ingested += len(triaged)
        self._seen_authors.update(c.user_id for c in batch)
        if triaged:
            self.last_triage_ms = round(
                sum(item.triage_latency_ms for item in triaged) / len(triaged),
                3,
            )

        saw_question = False
        for item in triaged:
            intent = item.classification.intent
            self.intent_counts[intent] += 1
            self._offer_to_host(item)
            if item.classification.is_safe and intent == "STEP_QUESTION":
                saw_question = True
            elif item.classification.is_safe and intent == "OFF_TOPIC_MATH":
                try:
                    await self._handle_off_topic(item, active_problem)
                except Exception:  # noqa: BLE001 - one bad comment must not stop ingestion
                    _LOGGER.exception("off-topic question dropped")

        if saw_question and active_problem is not None:
            top = self.triage_engine.get_top_question_clusters(active_problem.problem_id, limit=5)
            await self.stage_sink.push_event(
                "TRIAGE_QUEUE_UPDATED",
                {
                    "problem_id": active_problem.problem_id,
                    "clusters": [c.model_dump() for c in top],
                },
            )
        await self._emit_telemetry()

    def _offer_to_host(self, item: TriagedComment) -> None:
        found = item.classification
        kind = "question" if found.intent == "STEP_QUESTION" else found.social_kind
        if not found.is_safe or kind is None:
            return  # unsafe, spam or unrecognised: silently ignored
        candidate = Candidate(
            comment_id=item.raw.comment_id,
            user_id=item.raw.user_id,
            kind=kind,
            name=found.safe_username,
            text=item.raw.raw_text,
            at_ms=self.clock.now_ms(),
        )
        if self.chat_host.offer(candidate):
            self._fire_ws_event("ERROR", {"reason": "Có người xem báo mất tiếng hoặc mờ hình, kiểm tra đường truyền."})

    async def _handle_off_topic(self, item: TriagedComment, active_problem: Optional[PreVerifiedProblem]) -> None:
        # No approval UI exists for these, so mentor-approval mode never auto-airs a solved one.
        verdict = await self.verifier_agent.verify_triaged_comment(
            item,
            active_problem=active_problem,
            allow_off_topic_solve=self.allow_off_topic_solve and not self.mentor_approval_required,
        )
        now = item.raw.timestamp_ms
        entry = (
            CommentCluster(
                cluster_id=f"cls_off_{item.raw.comment_id}",
                problem_id=self.current_problem.problem_id,
                canonical_question=item.classification.sanitized_question or "",
                normalized_signature="off_topic",
                safe_usernames=[item.classification.safe_username],
                comment_ids=[item.raw.comment_id],
                first_seen_ms=now,
                last_seen_ms=now,
            ),
            verdict,
        )
        if not verdict.can_answer_on_air:
            self._off_topic_unsolved = entry
        elif len(self._off_topic_solved) < MAX_PENDING_OFF_TOPIC:
            self._off_topic_solved.append(entry)

    # ------------------------------------------------------------------ Loop 2: Stream Director FSM
    async def _director_loop(self) -> None:
        self.fsm.start()
        while not self.fsm.session_finished and not self._end_requested:
            if self.fsm.state == StreamState.SAFE_FALLBACK:
                await self._recovered_event.wait()
                self.choreographer.reset_silence_anchor()
                continue

            keep_ok = await self._handle_break_point()
            if not keep_ok:
                continue

            completed = await self._execute_current_state()
            if not completed:
                continue

            keep_ok = await self._handle_break_point()
            if not keep_ok:
                continue

            self.fsm.advance()

        if not self._end_requested:
            await self.stage_sink.push_event(
                "SESSION_ENDED",
                {"session_id": self.session_id, "problems_completed": self.problems_completed},
            )

    async def _handle_break_point(self) -> bool:
        """Process pending pause and queued operator announcements between blocks/states.

        Returns False if execution was diverted into SAFE_FALLBACK or session termination.
        """
        if self._end_requested or self.fsm.state == StreamState.SAFE_FALLBACK:
            return False

        while self.fsm.apply_pending_pause():
            self._resume_event.clear()
            if not self.fsm.is_paused:
                break
            await self._resume_event.wait()
            self.choreographer.reset_silence_anchor()
            if self._end_requested or self.fsm.state == StreamState.SAFE_FALLBACK:
                return False

        while True:
            ann_text = self.fsm.pop_announcement()
            if ann_text is None:
                break
            self._announcement_seq += 1
            ann_spec = BlockSpec(
                block_id=f"blk_announcement_{self._announcement_seq}",
                state=self.fsm.state.value,  # type: ignore[arg-type]
                problem_id=self.current_problem.problem_id if self.fsm.is_playing else None,
                display_text=f"[Thông báo] {ann_text}",
                speech_text=ann_text,
                avatar_mood="explaining",
            )
            outcome = await self.choreographer.play_one(ann_spec)
            self.announcements_played += 1
            if outcome.finish_reason == "aborted" or self.fsm.state == StreamState.SAFE_FALLBACK:
                return False
            while self.fsm.apply_pending_pause():
                self._resume_event.clear()
                if not self.fsm.is_paused:
                    break
                await self._resume_event.wait()
                self.choreographer.reset_silence_anchor()
                if self._end_requested or self.fsm.state == StreamState.SAFE_FALLBACK:
                    return False

        return not self._end_requested and self.fsm.state != StreamState.SAFE_FALLBACK

    async def _glance_at_chat(self, expected: StreamState) -> bool:
        """Between two lesson blocks, answer a fresh comment or two. True if a chat line was aired."""
        if self._end_requested or self.fsm.is_paused or self.fsm.state != expected:
            return False
        if expected == StreamState.COMMENT_QA_WINDOW:
            return False
        host, index = self.chat_host, self.fsm.problem_index
        if not host.ready(self.clock.now_ms(), index):
            return False
        problem = self.current_problem
        # Until the poll is locked nothing may hint at the answer.
        before_lock = expected in (StreamState.INTRO_HOOK, StreamState.PRESENT_PROBLEM, StreamState.COUNTDOWN_POLL)
        taught: Sequence = ()
        if expected == StreamState.STEP_BY_STEP_SOLUTION:
            taught = problem.verified_steps[: self.fsm.cursor]
        elif expected in (StreamState.CONVERSION_CTA, StreamState.TRANSITION_OR_OUTRO):
            taught = problem.verified_steps
        taught_ids = {s.step_id for s in taught}

        def _eligible(c: Candidate) -> bool:
            if c.kind != "question":
                return True
            cluster = self.triage_engine.find_cluster(c.comment_id)
            if cluster is None or cluster.problem_id != problem.problem_id or cluster.status in ("ANSWERED", "SKIPPED"):
                return False
            if before_lock:  # only "is it B?": it gets a no-comment line
                return cluster.normalized_signature.startswith("claim:") and cluster.cluster_id not in self._held_clusters
            return cluster.referenced_step_id in taught_ids and (
                not self.mentor_approval_required or cluster.status == "APPROVED"
            )

        def _asked_again(c: Candidate) -> bool:
            cluster = self.triage_engine.find_cluster(c.comment_id) if c.kind == "question" else None
            return (
                cluster is not None
                and cluster.problem_id == problem.problem_id
                and cluster.cluster_id in self._explained_clusters - self._reminded_clusters
            )

        # Someone who was not answered yet always comes before a reminder.
        now = self.clock.now_ms()
        batch = host.select(now, _eligible) or ([] if before_lock else host.select(now, _asked_again))
        if not batch:
            return False
        ids = [c.comment_id for c in batch]
        kind = batch[0].kind
        names = [c.name for c in batch]
        cluster: Optional[CommentCluster] = None
        outcome_name = "answered"
        self._chat_seq += 1
        try:
            if kind == "question":
                cluster = self.triage_engine.find_cluster(ids[0])
                assert cluster is not None
                ids = list(cluster.comment_ids)
                names = list(cluster.safe_usernames)
                if cluster.cluster_id in self._explained_clusters:
                    self._reminded_clusters.add(cluster.cluster_id)
                    step_ids = [s.step_id for s in problem.verified_steps]
                    step = cluster.referenced_step_id
                    where = f"bước {step_ids.index(step) + 1}" if step in step_ids else "phần lời giải"
                    kind, names, cluster = "again", [batch[0].name], None
            if cluster is not None and not before_lock:
                verdict = await self.clock.wait_for(self._verdict_for(cluster, problem), timeout=QA_ANSWER_WAIT_SEC)
                ans = await self.tutor_agent.answer_question(
                    SanitizedQuestion.from_cluster(cluster), verdict, active_problem=problem, use_llm=False
                )
                if len(ans.spoken_answer) > MAX_GLANCE_ANSWER_CHARS:  # say just the verified key point
                    point = next(s.key_point for s in taught if s.step_id == cluster.referenced_step_id)
                    brief = host.line("step", names, point) if short_point(point) else ""
                    ans = ans.model_copy(update={"spoken_answer": brief or ans.spoken_answer})
                if ans.escalated_to_mentor or len(ans.spoken_answer) > MAX_GLANCE_ANSWER_CHARS:
                    host.drop(batch)  # left for the QA window
                    return False
                spec = self.tutor_agent.build_qa_block(cluster, ans, problem).model_copy(
                    update={"block_id": f"blk_chat_{self._chat_seq}", "state": expected.value}
                )
            else:
                if cluster is not None:
                    self._held_clusters.add(cluster.cluster_id)
                    text = host.line("hold", names)
                else:
                    # the step just taught; in the transition it belongs to the problem just closed
                    text = host.line(kind, names, where if kind == "again" else taught[-1].key_point if taught else "")
                spec = self.tutor_agent.build_chat_block(
                    f"blk_chat_{self._chat_seq}",
                    expected.value,
                    text,
                    problem.problem_id if self.fsm.is_playing else None,
                )
            if self._end_requested or self.fsm.state != expected or self.fsm.is_paused:
                return False
            host.pick(ids)
            if kind == "material":
                for c in batch:
                    self.triage_engine.enqueue_for_mentor(
                        raw_question=c.text,
                        reason="material_or_schedule",
                        author_ref=c.name or c.user_id,
                        comment_id=c.comment_id,
                        problem_id=problem.problem_id,
                    )
                host.resolve(ids, "deferred")
            self.choreographer.reset_silence_anchor()
            outcome = await self.choreographer.play_one(spec)
        except Exception:  # noqa: BLE001 - chat must never stop the lesson
            _LOGGER.exception("chat turn dropped")
            host.resolve(ids, "cancelled", "error")
            host.drop(batch)
            return False
        host.spoke(batch, self.clock.now_ms(), index)
        if outcome.finish_reason == "aborted":
            skipped = self.fsm.consume_skip()  # the operator skipped this line, not the lesson
            host.resolve(ids, "cancelled", "operator_skip" if skipped else "kill_switch_or_session_end")
            if cluster is not None and not before_lock:
                self.triage_engine.update_cluster_status(cluster.cluster_id, "SKIPPED")
            return True
        host.resolve(ids, outcome_name)
        if cluster is not None and not before_lock:
            self.triage_engine.update_cluster_status(cluster.cluster_id, "ANSWERED")
            self._explained_clusters.add(cluster.cluster_id)
            self.clusters_answered += 1
        return True

    async def _play_state_blocks(
        self,
        expected_state: StreamState,
        all_specs: Sequence[BlockSpec],
    ) -> bool:
        """Play `all_specs[self.fsm.cursor:]` with pre-buffering, updating `fsm.cursor` per block."""
        start_cursor = min(self.fsm.cursor, len(all_specs))
        remaining_specs = list(all_specs[start_cursor:])
        if not remaining_specs:
            return True

        async def _before_block(rel_idx: int, _spec: BlockSpec) -> bool:
            if self.fsm.state != expected_state or self._end_requested:
                return False
            if self.fsm.consume_skip():
                return False
            ok = await self._handle_break_point()
            if not ok or self.fsm.state != expected_state:
                return False
            self.fsm.cursor = start_cursor + rel_idx
            return True

        async def _after_block(rel_idx: int, outcome: PlaybackOutcome) -> bool:
            if self.fsm.state != expected_state or self._end_requested:
                return False
            if outcome.finish_reason == "aborted":
                return self.fsm.consume_skip()
            self.fsm.cursor = start_cursor + rel_idx + 1
            if self.fsm.consume_skip():
                return False
            if not await self._handle_break_point():
                return False
            if await self._glance_at_chat(expected_state):
                return self.fsm.state == expected_state and await self._handle_break_point()
            return self.fsm.state == expected_state

        await self.choreographer.play_sequence(
            remaining_specs,
            on_before_block=_before_block,
            on_after_block=_after_block,
        )
        if self._end_requested or self.fsm.state != expected_state:
            return False
        self.fsm.consume_skip()
        return True

    async def _execute_current_state(self) -> bool:
        st = self.fsm.state
        problem = self.current_problem

        if st == StreamState.INTRO_HOOK:
            self.chat_adapter.set_problem_context(problem, poll_open=False)
            specs = self.tutor_agent.build_intro_blocks(
                total_problems=len(self.problems), walkthrough=self._walkthrough
            )
            return await self._play_state_blocks(st, specs)

        if st == StreamState.PRESENT_PROBLEM:
            if problem.problem_id not in self._initialized_problem_ids:
                self._initialized_problem_ids.add(problem.problem_id)
                self.triage_engine.reset_poll(problem.problem_id)
            self.chat_adapter.set_problem_context(problem, poll_open=False)
            specs = self.tutor_agent.build_present_problem_blocks(
                problem=problem,
                problem_number=self.fsm.problem_index + 1,
                total_problems=len(self.problems),
            )
            return await self._play_state_blocks(st, specs)

        if st == StreamState.COUNTDOWN_POLL:
            return await self._run_countdown_poll(problem)

        if st == StreamState.REVEAL_TRAP_AND_STATS:
            self.triage_engine.set_poll_locked(problem.problem_id, True)
            self.chat_adapter.set_problem_context(problem, poll_open=False)
            snapshot = self.triage_engine.get_poll_snapshot(problem.problem_id, remaining_sec=0)
            self.poll_snapshots[problem.problem_id] = snapshot
            await self.stage_sink.push_event("POLL_UPDATED", snapshot.model_dump())
            specs = self.tutor_agent.build_reveal_trap_blocks(problem, snapshot)
            return await self._play_state_blocks(st, specs)

        if st == StreamState.STEP_BY_STEP_SOLUTION:
            for cluster, verdict in self._qa_candidates(problem, require_approved=False):
                self._prepare_answer(cluster, problem, verdict)
            step_specs: list[BlockSpec] = []
            for idx, step in enumerate(problem.verified_steps):
                verdict = await self.verifier_agent.verify_problem_step(problem, step)
                if not verdict.sympy_verified:
                    await self.trigger_emergency_fallback(
                        reason=f"step_verification_failed:{problem.problem_id}:{step.step_id}",
                        operator_initiated=False,
                    )
                    return False
                step_specs.append(
                    self.tutor_agent.build_step_solution_block(
                        problem=problem,
                        step=step,
                        step_verdict=verdict,
                        step_index=idx,
                    )
                )
            return await self._play_state_blocks(st, step_specs)

        if st == StreamState.COMMENT_QA_WINDOW:
            return await self._run_qa_window(problem)

        if st == StreamState.CONVERSION_CTA:
            specs = self.tutor_agent.build_conversion_cta_blocks(problem)
            done = await self._play_state_blocks(st, specs)
            if done:
                self.problems_completed = max(self.problems_completed, self.fsm.problem_index + 1)
            return done

        if st == StreamState.TRANSITION_OR_OUTRO:
            if self.fsm.has_more_problems:
                spec = self.tutor_agent.build_transition_block(
                    next_problem_number=self.fsm.problem_index + 2,
                    total_problems=len(self.problems),
                )
                return await self._play_state_blocks(st, [spec])
            return True

        if st == StreamState.OUTRO_SUMMARY:
            total_votes = sum(s.total_votes for s in self.poll_snapshots.values())
            specs = self.tutor_agent.build_outro_summary_blocks(
                total_problems=len(self.problems),
                total_votes=total_votes,
                walkthrough=self._walkthrough,
            )
            return await self._play_state_blocks(st, specs)

        return False

    async def _run_countdown_poll(self, problem: PreVerifiedProblem) -> bool:
        self.triage_engine.set_poll_locked(problem.problem_id, False)
        self.chat_adapter.set_problem_context(problem, poll_open=True)
        self.choreographer.reset_silence_anchor()
        spoken_marks: set[int] = {m for m in (20, 40) if m < self.fsm.cursor}

        while self.fsm.cursor < self.poll_duration_sec:
            if self._end_requested or self.fsm.state != StreamState.COUNTDOWN_POLL:
                return False
            if self.fsm.consume_skip():
                break
            ok = await self._handle_break_point()
            if not ok or self.fsm.state != StreamState.COUNTDOWN_POLL:
                return False

            remaining = max(0, self.poll_duration_sec - self.fsm.cursor)
            snap = self.triage_engine.get_poll_snapshot(problem.problem_id, remaining_sec=remaining)
            await self.stage_sink.push_event("POLL_UPDATED", snap.model_dump())

            # Spec 3.1.4: short encouragement nudges at 20s and 40s without revealing the answer
            due_mark = next(
                (m for m in (20, 40) if m not in spoken_marks and self.fsm.cursor >= m and m < self.poll_duration_sec),
                None,
            )
            if due_mark is not None:
                spoken_marks.add(due_mark)
                self.choreographer.reset_silence_anchor()
                before_ms = self.clock.now_ms()
                nudge = self.tutor_agent.build_poll_nudge_block(problem, due_mark, snap)
                outcome = await self.choreographer.play_one(nudge)
                if self.fsm.state != StreamState.COUNTDOWN_POLL or self._end_requested:
                    return False
                if outcome.finish_reason == "aborted" and self.fsm.consume_skip():
                    break
                elapsed_nudge_sec = max(1, round((self.clock.now_ms() - before_ms) / 1000))
                self.fsm.cursor = min(self.poll_duration_sec, self.fsm.cursor + elapsed_nudge_sec)
                continue

            if remaining >= MIN_COUNTDOWN_SEC_FOR_CHAT:
                before_ms = self.clock.now_ms()
                if await self._glance_at_chat(StreamState.COUNTDOWN_POLL):
                    elapsed_chat_sec = max(1, round((self.clock.now_ms() - before_ms) / 1000))
                    self.fsm.cursor = min(self.poll_duration_sec, self.fsm.cursor + elapsed_chat_sec)
                    self.choreographer.reset_silence_anchor()
                    continue

            self._poll_wake_event.clear()
            try:
                await self.clock.wait_for(self._poll_wake_event.wait(), timeout=1.0)
            except asyncio.TimeoutError:
                self.fsm.cursor += 1
            finally:
                # Intentional student voting countdown time is not dead-air silence
                self.choreographer.reset_silence_anchor()

        self.choreographer.reset_silence_anchor()
        if self._end_requested or self.fsm.state != StreamState.COUNTDOWN_POLL:
            return False
        self.triage_engine.set_poll_locked(problem.problem_id, True)
        self.chat_adapter.set_problem_context(problem, poll_open=False)
        return True

    def _qa_candidates(
        self, problem: PreVerifiedProblem, require_approved: bool
    ) -> list[tuple[CommentCluster, Optional[VerifierVerdict]]]:
        # Solved off-topic answers keep one of the two slots; clusters and they never exceed two together.
        solved = [] if self.mentor_approval_required else list(self._off_topic_solved)
        clusters = self.triage_engine.get_top_question_clusters(
            problem_id=problem.problem_id,
            limit=MAX_ANSWERS_PER_QA_WINDOW - min(1, len(solved)),
            require_approved=require_approved,
        )
        items: list[tuple[CommentCluster, Optional[VerifierVerdict]]] = [(c, None) for c in clusters]
        items.extend(solved[: MAX_ANSWERS_PER_QA_WINDOW - len(items)])
        return items

    async def _verdict_for(self, cluster: CommentCluster, problem: PreVerifiedProblem) -> VerifierVerdict:
        verdict = self._verdicts.get(cluster.cluster_id)
        if verdict is None:
            verdict = await self.verifier_agent.verify_cluster(cluster, active_problem=problem)
            self._verdicts[cluster.cluster_id] = verdict
        return verdict

    def _prepare_answer(
        self,
        cluster: CommentCluster,
        problem: PreVerifiedProblem,
        verdict: Optional[VerifierVerdict] = None,
    ) -> asyncio.Task[TutorAnswerResult]:
        if verdict is not None:
            self._verdicts[cluster.cluster_id] = verdict
        task = self._prepared.get(cluster.cluster_id)
        if task is None:

            async def _answer() -> TutorAnswerResult:
                found = await self._verdict_for(cluster, problem)
                ans = await self.tutor_agent.answer_question(
                    SanitizedQuestion.from_cluster(cluster), found, active_problem=problem
                )
                if self.choreographer.fillers:  # a slow voice
                    ahead = asyncio.create_task(self._read_ahead(ans.spoken_answer))
                    self._bg_event_tasks.add(ahead)
                    ahead.add_done_callback(self._bg_event_tasks.discard)
                return ans

            task = self._prepared[cluster.cluster_id] = asyncio.create_task(_answer())
            task.add_done_callback(lambda t: t.cancelled() or t.exception())
        return task

    def _cancel_prepared(self) -> None:
        for task in self._prepared.values():
            task.cancel()
        self._prepared.clear()

    def _may_air(self, cluster: CommentCluster, verdict: VerifierVerdict) -> bool:
        """Checked at airtime: the operator may have skipped or not yet approved the cluster."""
        if cluster.status == "SKIPPED":
            return False
        # Unverifiable items only air the fixed mentor line.
        return not self.mentor_approval_required or cluster.status == "APPROVED" or not verdict.can_answer_on_air

    async def _run_qa_window(self, problem: PreVerifiedProblem) -> bool:
        skip_seq = self._skip_seq
        candidates = self._qa_candidates(problem, require_approved=self.mentor_approval_required)
        solved_ids = {c.cluster_id for c, v in candidates if v is not None}
        for c, _ in candidates:
            self.chat_host.pick(c.comment_ids)
        tasks = {c.cluster_id: self._prepare_answer(c, problem, v) for c, v in candidates}
        if tasks:
            try:
                await self.clock.wait_for(asyncio.wait(list(tasks.values())), timeout=QA_ANSWER_WAIT_SEC)
            except asyncio.TimeoutError:
                pass
        if self._end_requested or self.fsm.state != StreamState.COMMENT_QA_WINDOW:
            return False

        items: list[tuple[CommentCluster, VerifierVerdict, TutorAnswerResult]] = []
        for cluster, _ in candidates:
            task = tasks[cluster.cluster_id]
            try:
                if task.done() and not task.cancelled():
                    ans = task.result()
                    verdict = self._verdicts[cluster.cluster_id]
                else:  # too slow: air the verified fact now
                    task.cancel()
                    verdict = await self._verdict_for(cluster, problem)
                    ans = await self.tutor_agent.answer_question(
                        SanitizedQuestion.from_cluster(cluster), verdict, active_problem=problem, use_llm=False
                    )
            except Exception:  # noqa: BLE001 - one bad cluster must not lose the others
                _LOGGER.exception("cluster %s skipped: answer failed", cluster.cluster_id)
                self.triage_engine.update_cluster_status(cluster.cluster_id, "SKIPPED")
                self.triage_engine.enqueue_for_mentor(
                    raw_question=cluster.canonical_question,
                    reason="answer_failed",
                    author_ref=next((n for n in cluster.safe_usernames if n), "unknown"),
                    comment_id=cluster.comment_ids[0] if cluster.comment_ids else None,
                    problem_id=problem.problem_id,
                )
                self.chat_host.resolve(cluster.comment_ids, "deferred")
                continue
            items.append((cluster, verdict, ans))
        self._cancel_prepared()  # whatever was prepared but not chosen

        deferral = self._off_topic_unsolved
        already_deferred = problem.problem_id in self._deferred_problem_ids or any(
            not v.can_answer_on_air for _, v, _ in items
        )
        if deferral is not None and not already_deferred and len(items) < MAX_ANSWERS_PER_QA_WINDOW:
            cluster, verdict = deferral
            try:
                ans = await self.tutor_agent.answer_question(
                    SanitizedQuestion.from_cluster(cluster), verdict, active_problem=problem
                )
                items.append((cluster, verdict, ans))
            except Exception:  # noqa: BLE001
                _LOGGER.exception("cluster %s skipped: answer failed", cluster.cluster_id)

        # Spec 3.1.7: skip immediately to next state when queue has no pending questions
        if not items:
            return True

        qa_specs = [
            self.tutor_agent.build_qa_block(cluster, ans, problem, seq_index=idx)
            for idx, (cluster, _, ans) in enumerate(items, start=1)
        ]
        aired: list[tuple[CommentCluster, TutorAnswerResult]] = []
        # One block at a time so each cluster's status is read right before it airs.
        for idx, (cluster, verdict, ans) in enumerate(items):
            if self._skip_seq != skip_seq:
                self.fsm.consume_skip()
                for skipped, _, _ in items[idx:]:
                    self.chat_host.resolve(skipped.comment_ids, "cancelled", "operator_skip")
                break
            self.chat_host.pick(cluster.comment_ids)
            if not self._may_air(cluster, verdict):
                self.chat_host.resolve(cluster.comment_ids, "cancelled", "operator_skipped_cluster")
                self.fsm.cursor = max(self.fsm.cursor, idx + 1)
                continue
            if not await self._play_state_blocks(StreamState.COMMENT_QA_WINDOW, qa_specs[: idx + 1]):
                return False
            aired.append((cluster, ans))
            if self._skip_seq != skip_seq:
                self.chat_host.resolve(cluster.comment_ids, "cancelled", "operator_skip")
            else:
                self.chat_host.resolve(cluster.comment_ids, "deferred" if ans.escalated_to_mentor else "answered")
                if not ans.escalated_to_mentor:
                    self._explained_clusters.add(cluster.cluster_id)

        escalated = sum(ans.escalated_to_mentor for _, ans in aired)
        self.clusters_escalated += escalated
        self.clusters_answered += len(aired) - escalated
        for cluster, _ in aired:
            self.triage_engine.update_cluster_status(cluster.cluster_id, "ANSWERED")
        self._off_topic_solved = [e for e in self._off_topic_solved if e[0].cluster_id not in solved_ids]
        if escalated:
            self._deferred_problem_ids.add(problem.problem_id)
            self._off_topic_unsolved = None
        return True

    # ------------------------------------------------------------------ telemetry & SQLite helpers
    def _schedule_state_ws_event(self, rec: TransitionRecord) -> None:
        self._fire_ws_event(
            "FSM_STATE_CHANGED",
            {
                "from_state": rec.from_state.value,
                "to_state": rec.to_state.value,
                "trigger": rec.trigger,
                "problem_index": rec.problem_index,
                "at_ms": rec.at_ms,
            },
        )

    def _fire_ws_event(self, event_type: str, payload: dict[str, object]) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        task = loop.create_task(self.stage_sink.push_event(event_type, payload))  # type: ignore[arg-type]
        self._bg_event_tasks.add(task)
        task.add_done_callback(self._bg_event_tasks.discard)

    async def _emit_telemetry(self) -> None:
        elapsed_min = max(1e-6, self.clock.now_ms() / 60_000.0)
        cpm = round(self.total_comments_ingested / elapsed_min, 1)
        telemetry = LatencyTelemetry(
            triage_ms=self.last_triage_ms,
            sympy_ms=self.verifier_agent.last_sympy_latency_ms,
            llm_ms=self.tutor_agent.last_llm_latency_ms,
            tts_ms=self.choreographer.last_tts_latency_ms,
            estimated_cost_usd=self.tutor_agent.total_cost_usd,
            comments_per_min=cpm,
            viewer_count=len(self._seen_authors),
            dead_air_ms=self.choreographer.total_dead_air_ms,
            prebuffer_ready_count=self.choreographer.prebuffer_ready_count,
        )
        await self.stage_sink.push_event("TELEMETRY_UPDATED", telemetry.model_dump())

    def _query_sqlite_counts(self) -> tuple[int, int]:
        conn = self.triage_engine._conn
        cur = conn.cursor()
        mentor_cnt = int(cur.execute("SELECT COUNT(*) FROM mentor_queue").fetchone()[0])
        mod_cnt = int(cur.execute("SELECT COUNT(*) FROM moderation_log").fetchone()[0])
        return mentor_cnt, mod_cnt
