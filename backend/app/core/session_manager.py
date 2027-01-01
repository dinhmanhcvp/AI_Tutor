"""Runs at most one livestream session and always leaves a report behind."""

from __future__ import annotations

import asyncio
import logging
import uuid
from pathlib import Path
from typing import Any, Callable, Optional

from app.adapters.chat.base import BaseChatAdapter
from app.adapters.factory import create_chat_adapter, create_llm_adapter, create_tts_adapter
from app.adapters.llm.base import BaseLLMAdapter
from app.adapters.stage.websocket_stage import NO_SESSION, WebSocketStage
from app.adapters.tts.base import BaseTTSAdapter
from app.adapters.tts.vieneu_adapter import VieneuError
from app.config import AppSettings
from app.core.audio_choreographer import DEFAULT_FALLBACK_SPEECH, FILLER_LINES
from app.core.clock import Clock
from app.core.report_generator import RecordingStageSink, export_session
from app.core.session_factory import build_harness
from app.core.state_machine import InvalidTransitionError, TransitionRecord
from app.core.stream_harness import SessionSummary, StreamHarness
from app.schemas.problem import PreVerifiedProblem, ProblemBank
from app.schemas.ws_events import OperatorCommandPayload

logger = logging.getLogger(__name__)

CLUSTER_COMMANDS = ("APPROVE_CLUSTER", "SKIP_CLUSTER", "PRIORITIZE_CLUSTER")


class SessionError(Exception):
    """A refused command; the message is safe to show to the operator."""


def load_problems(settings: AppSettings) -> list[PreVerifiedProblem]:
    return ProblemBank.model_validate_json(Path(settings.problem_bank_path).read_text(encoding="utf-8")).problems


def _partial_summary(harness: StreamHarness, started_ms: int) -> SessionSummary:
    """What is known about a session whose `run()` did not return."""
    audio = harness.choreographer
    elapsed = round((harness.clock.now_ms() - started_ms) / 1000.0, 3)
    return SessionSummary(
        session_id=harness.session_id,
        problems_completed=harness.problems_completed,
        virtual_elapsed_sec=elapsed,
        wall_elapsed_sec=elapsed,
        transitions=list(harness.fsm.history),
        blocks_played=len(audio.history),
        announcements_played=harness.announcements_played,
        tts_fallbacks=audio.fallback_count,
        watchdog_timeouts=audio.watchdog_timeouts,
        ignored_finished_events=audio.ignored_finished_events,
        max_silence_ms=audio.max_silence_ms,
        total_dead_air_ms=audio.total_dead_air_ms,
        total_comments_ingested=harness.total_comments_ingested,
        intent_counts=dict(harness.intent_counts),
        poll_snapshots=dict(harness.poll_snapshots),
        clusters_answered=harness.clusters_answered,
        clusters_escalated=harness.clusters_escalated,
    )


class SessionManager:
    def __init__(
        self,
        settings: AppSettings,
        stage: WebSocketStage,
        clock: Clock,
        *,
        chat_factory: Callable[[AppSettings, Clock], BaseChatAdapter] = create_chat_adapter,
        tts_factory: Callable[[AppSettings, Clock], BaseTTSAdapter] = create_tts_adapter,
        llm_factory: Callable[[AppSettings], BaseLLMAdapter] = create_llm_adapter,
    ) -> None:
        self.settings = settings
        self.stage = stage
        self.clock = clock
        self._chat_factory = chat_factory
        self._tts_factory = tts_factory
        self._llm_factory = llm_factory
        self.harness: Optional[StreamHarness] = None
        self.task: Optional[asyncio.Task[None]] = None
        self._ingestion_reported = False
        self._started_ms: Optional[int] = None
        self._last_ended: Optional[dict[str, str]] = None
        self._preparing: Optional[dict[str, int]] = None  # reading ahead, not on air yet

    @property
    def running(self) -> bool:
        return self.task is not None and not self.task.done()

    def start(self, problem_ids: Optional[list[str]] = None, stream_mode: Optional[str] = None) -> None:
        """Synchronous on purpose: two START commands cannot interleave."""
        if self.running:
            raise SessionError("Đang có một phiên chạy.")
        try:
            problems = load_problems(self.settings)
        except (OSError, ValueError):
            logger.exception("problem bank unreadable")
            raise SessionError("Không đọc được ngân hàng đề.") from None
        # Numbered by bank position, so a short link stays the same whichever problems are picked.
        public = str(getattr(self.settings, "public_web_url", "")).split("://")[-1].rstrip("/")
        links = {p.problem_id: f"{public}/c/{n}" for n, p in enumerate(problems, start=1)} if public else {}
        if problem_ids:
            bank = {p.problem_id: p for p in problems}
            unknown = [i for i in problem_ids if i not in bank]
            if unknown:
                raise SessionError(f"Không có đề: {', '.join(unknown)[:200]}")
            if len(set(problem_ids)) != len(problem_ids):
                raise SessionError("Một đề được chọn hai lần.")
            problems = [bank[i] for i in problem_ids]
        settings = self.settings.model_copy(update={"stream_mode": stream_mode}) if stream_mode else self.settings
        unverified = [p.problem_id for p in problems if not p.verified]
        if unverified:
            raise SessionError(f"Có đề chưa kiểm chứng: {', '.join(unverified)[:200]}")

        session_id = f"sess_{uuid.uuid4().hex[:8]}"
        trace = Path(self.settings.exports_dir) / f"session_{session_id}" / "trace.jsonl"
        sink = RecordingStageSink(self.stage, trace, self.clock)
        try:
            llm = self._llm_factory(self.settings)
            harness = build_harness(
                settings,
                problems,
                self.clock,
                self._chat_factory(self.settings, self.clock),
                self._tts_factory(self.settings, self.clock),
                sink,
                llm,
                session_id=session_id,
                on_state_change=self._on_state_change,
                on_comment_triaged=sink.record_comment,
            )
        except VieneuError as exc:
            raise SessionError(str(exc)) from None
        except Exception as exc:
            logger.exception("session could not be built")
            # Our factories raise these two with a readable, secret-free reason.
            detail = f": {exc}" if isinstance(exc, (NotImplementedError, RuntimeError)) else ""
            raise SessionError(f"Không khởi tạo được phiên ({type(exc).__name__}{detail})"[:300]) from None
        harness.tutor_agent.check_links = links
        self.harness = harness
        self._ingestion_reported = False
        self._started_ms = self.clock.now_ms()
        self._last_ended = None
        self.stage.begin_session(session_id)
        self.task = asyncio.create_task(self._run(harness, llm), name="tutor-session")

    async def command(self, payload: OperatorCommandPayload) -> None:
        if payload.command == "START":
            self.start(payload.problem_ids, payload.stream_mode)
            return
        if not self.running or self.harness is None:
            raise SessionError("Chưa có phiên nào chạy.")
        if payload.command in CLUSTER_COMMANDS and not payload.target_id:
            raise SessionError("Thiếu target_id.")
        if payload.command == "SET_MENTOR_APPROVAL" and payload.enabled is None:
            raise SessionError("Thiếu enabled.")
        if self._preparing is not None and self.task is not None:
            if payload.command != "END_SESSION":
                raise SessionError("Đang chuẩn bị giọng đọc, chưa lên sóng.")
            self.task.cancel()
            await asyncio.wait({self.task})
            return
        try:
            await self.harness.handle_operator_command(payload)
        except (InvalidTransitionError, ValueError) as exc:
            raise SessionError(str(exc)[:200]) from None

    def snapshot(self) -> dict[str, Any]:
        """Everything a studio that joins late needs; carries raw viewer text, never send it to a stage."""
        harness, running = self.harness, self.running
        data: dict[str, Any] = {
            "paused": False, "approval": None, "started_at_ms": None, "questions": [],
            "mentor": [], "blocked": [], "blocked_total": 0, "ended": self._last_ended, "preparing": self._preparing,
        }
        if harness is None:
            return data
        triage = harness.triage_engine
        # shortcut: 200 non-urgent rows, the studio keeps no more than that.
        mentor = sorted(triage.get_mentor_queue(), key=lambda e: not e.reason.startswith("urgent_wellbeing"))
        urgent = sum(e.reason.startswith("urgent_wellbeing") for e in mentor)
        blocked = triage.get_moderation_logs()
        data["mentor"] = [e.model_dump() for e in mentor[: urgent + 200]]
        data["blocked"] = [e.model_dump() for e in blocked[-50:]]
        data["blocked_total"] = len(blocked)
        if running:
            data["paused"] = harness.fsm.is_paused or harness.fsm.pause_requested
            data["approval"] = harness.mentor_approval_required
            data["started_at_ms"] = self._started_ms if self._preparing is None else None
            if harness.fsm.is_playing:
                top = triage.get_top_question_clusters(harness.current_problem.problem_id, limit=5)
                data["questions"] = [c.model_dump() for c in top]
        return data

    async def stop(self, grace_sec: float = 5.0) -> None:
        """Server shutdown: ask politely, then cancel; `_run` exports the report either way."""
        if not self.running or self.task is None or self.harness is None:
            return
        try:
            if self._preparing is not None:
                self.task.cancel()
            else:
                await self.harness.request_end_session()
        except Exception:
            logger.exception("graceful end failed, cancelling")
            grace_sec = 0
        await asyncio.wait({self.task}, timeout=grace_sec)
        if not self.task.done():
            self.task.cancel()
            await asyncio.wait({self.task})

    def _on_state_change(self, _rec: TransitionRecord) -> None:
        """The harness awaits its comment loop only at the end, so a dead one is noticed here."""
        task = self.harness._ingestion_task if self.harness is not None else None
        if task is None or self._ingestion_reported or not task.done() or task.cancelled() or not task.exception():
            return
        self._ingestion_reported = True
        logger.error("comment loop died", exc_info=task.exception())
        self.stage.notify_studio_error(f"Vòng đọc bình luận đã dừng ({type(task.exception()).__name__}).")

    async def _prepare_voice(self, harness: StreamHarness) -> bool:
        """A voice slower than speech reads every fixed line first. False: cancelled or impossible, nothing aired."""
        tts, audio = harness.tts_adapter, harness.choreographer
        if not hasattr(tts, "prewarm"):
            return True
        reason = ""
        try:
            await self._show_progress(0, 0)
            await tts.prewarm(await harness.fixed_sentences(), self._show_progress)
            audio.fallback_audio = await tts.synthesize("fallback", DEFAULT_FALLBACK_SPEECH)
            audio.fillers = [await tts.synthesize(f"filler_{i}", line) for i, line in enumerate(FILLER_LINES)]
            audio.on_tts_fallback = self._on_tts_fallback
            return True
        except asyncio.CancelledError:  # the operator or the server shutdown
            return False
        except Exception as exc:
            logger.exception("voice could not be prepared")
            reason = str(exc) if isinstance(exc, VieneuError) else f"Không chuẩn bị được giọng đọc ({type(exc).__name__})."
            return False
        finally:
            self._preparing = None
            await self.stage.push_event("VOICE_PREPARING", {"active": False, "reason": reason})

    async def _show_progress(self, done: int, total: int) -> None:
        self._preparing = {"done": done, "total": total}
        await self.stage.push_event("VOICE_PREPARING", {"active": True, **self._preparing})

    def _on_tts_fallback(self, _block_id: str, reason: str) -> None:
        if reason.startswith("tts_error"):
            self.stage.notify_studio_error("Giọng đọc đang lỗi, có đoạn chỉ hiện chữ trên bảng.")

    async def _run(self, harness: StreamHarness, llm: BaseLLMAdapter) -> None:
        try:
            if await self._prepare_voice(harness):
                await self._broadcast(harness)
            else:
                self.stage.begin_session(NO_SESSION)
        finally:
            await self._release(harness, llm)

    async def _broadcast(self, harness: StreamHarness) -> None:
        started_ms = self._started_ms = self.clock.now_ms()
        detail: dict[str, str] = {}
        summary: Optional[SessionSummary] = None
        status = "completed"
        try:
            summary = await harness.run()
            if harness.problems_completed < len(harness.problems):
                status = "stopped"
        except asyncio.CancelledError:  # only stop() cancels this task, and it still wants the report
            status = "stopped"
        except Exception as exc:
            logger.exception("session %s crashed", harness.session_id)
            status, detail["error"] = "error", type(exc).__name__
        try:
            path = export_session(
                summary or _partial_summary(harness, started_ms),
                harness.problems,
                harness.triage_engine.get_all_clusters(),
                self.settings.exports_dir,
                cost={"llm_usd": harness.tutor_agent.total_cost_usd},
            )
            detail["report"] = path.name
        except Exception as exc:
            logger.exception("report export failed")
            detail["report_error"] = type(exc).__name__
        finally:
            self._last_ended = {"status": status, **detail}
            self.stage.end_session(status, **detail)

    @staticmethod
    async def _release(harness: StreamHarness, llm: BaseLLMAdapter) -> None:
        try:
            harness.triage_engine.close()
            harness.verifier_agent.sandbox.close()
            if hasattr(llm, "aclose"):
                await llm.aclose()
        except Exception:
            logger.exception("session cleanup failed")
