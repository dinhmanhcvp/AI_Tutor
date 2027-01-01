"""Audio-Visual Choreographer with Lookahead Pre-buffer, TTS Retry, and Zero-Dead-Air Fallback.

Responsibilities (MASTER_ARCHITECTURE 3.2, CONTEXT.md Rule #5, tasks/core-p2.md Round 2 #1):
- Pre-buffer TimelineBlock[N+1] in background asyncio task(s) while TimelineBlock[N] plays on /stage.
- Advance playback upon valid BLOCK_PLAYBACK_FINISHED for the active block OR watchdog timeout
  `duration_ms + 1500ms`.
- Ignore duplicate, stale, or out-of-order BLOCK_PLAYBACK_FINISHED events.
- When TTS fails or hangs, air a pre-built, pre-normalized SAFE_FALLBACK waiting block (so silence
  never exceeds 3 seconds) while retrying TTS for the target block in parallel. If all retry
  attempts are exhausted, still emit the target block with its full `display_text` and
  `board_actions` so no pedagogical step is ever lost or reordered on the whiteboard.
"""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Literal, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field

from app.adapters.stage.base import BaseStageSink
from app.adapters.tts.base import BaseTTSAdapter, TTSResult, prepare_tts_text
from app.core.clock import Clock
from app.schemas.timeline import AvatarMood, BoardAction, FSMState, TimelineBlock
from app.tools.whiteboard_tools import avatar_set_state, board_show_fallback

DEFAULT_FALLBACK_DISPLAY = "Đang cập nhật dữ liệu đề bài, các bạn chờ 10 giây nhé!"
DEFAULT_FALLBACK_SPEECH = (
    "Hệ thống đang đồng bộ dữ liệu đề bài, các em quan sát bảng trắng và chờ thầy trong giây lát nhé."
)
DEFAULT_FALLBACK_AUDIO_URL = "/media/tts/fallback_prebuilt.mp3"
DEFAULT_FALLBACK_DURATION_MS = 2400

# Said while a slow voice is still reading the next block; the board stays as it is.
FILLER_LINES = (
    "Các em chờ thầy một chút nhé.",
    "Trong lúc chờ, các em nhìn lại phần trên bảng giúp thầy nhé.",
    "Thầy vẫn đang xem đây, một chút nữa thôi.",
    "Bạn nào cần thì tranh thủ ghi lại vào vở nhé.",
)
# A block that takes longer than this is shown without its own voice.
PATIENT_TIMEOUT_MS = 150_000

FinishReason = Literal["playback_finished", "watchdog_timeout", "aborted"]


class BlockSpec(BaseModel):
    """Specification of an upcoming broadcast block prior to TTS synthesis."""

    model_config = ConfigDict(extra="forbid")

    block_id: str = Field(min_length=1)
    state: FSMState
    display_text: str = Field(min_length=1)
    speech_text: Optional[str] = None
    problem_id: Optional[str] = None
    avatar_mood: AvatarMood = "explaining"
    board_actions: list[BoardAction] = Field(default_factory=list)


@dataclass(frozen=True)
class PlaybackOutcome:
    """Telemetry record for a single played TimelineBlock."""

    block: TimelineBlock
    used_fallback: bool
    fallback_reason: Optional[str]
    finish_reason: FinishReason
    pushed_at_ms: int
    finished_at_ms: int
    silence_before_push_ms: int
    tts_latency_ms: float
    attempts_used: int = 1
    interlude_fallbacks: int = 0


@dataclass
class _PrebufferEntry:
    spec: BlockSpec
    enqueued_at_ms: int
    synth_task: Optional[asyncio.Task[None]] = None
    ready_block: Optional[TimelineBlock] = None
    attempts_used: int = 0
    last_error: Optional[str] = None
    tts_latency_ms: float = 0.0


class AudioChoreographer:
    """Lookahead pre-buffering audio-visual sync controller with retry & step-preserving fallback."""

    def __init__(
        self,
        clock: Clock,
        tts_adapter: BaseTTSAdapter,
        stage_sink: BaseStageSink,
        prebuffer_size: int = 1,
        playback_grace_ms: int = 1500,
        max_dead_air_ms: int = 3000,
        tts_timeout_ms: Optional[int] = None,
        max_tts_attempts: int = 3,
        on_tts_fallback: Optional[Callable[[str, str], None]] = None,
    ) -> None:
        if prebuffer_size < 1:
            raise ValueError("prebuffer_size must be >= 1")
        if playback_grace_ms < 0:
            raise ValueError("playback_grace_ms must be >= 0")
        if max_dead_air_ms < 1000:
            raise ValueError("max_dead_air_ms must be >= 1000")
        if max_tts_attempts < 1:
            raise ValueError("max_tts_attempts must be >= 1")

        self.clock = clock
        self.tts = tts_adapter
        self.stage = stage_sink
        self.prebuffer_size = prebuffer_size
        self.playback_grace_ms = playback_grace_ms
        self.max_dead_air_ms = max_dead_air_ms
        default_timeout = max(400, max_dead_air_ms - 600)
        self.tts_timeout_ms = min(tts_timeout_ms, default_timeout) if tts_timeout_ms is not None else default_timeout
        self.max_tts_attempts = max_tts_attempts
        self.on_tts_fallback = on_tts_fallback

        # Pre-normalize fallback speech once at startup so fallback requires zero live TTS calls
        self._fallback_tts_text = prepare_tts_text(DEFAULT_FALLBACK_SPEECH)

        # Set for a voice slower than the silence limit: fillers then cover one patient attempt.
        self.fillers: list[TTSResult] = []
        self.fallback_audio: Optional[TTSResult] = None
        self._fillers_said = 0
        self._aborts = 0

        self._queue: deque[_PrebufferEntry] = deque()
        self._bg_tasks: set[asyncio.Task[None]] = set()

        self._active_block: Optional[TimelineBlock] = None
        self._active_finished_event: Optional[asyncio.Event] = None
        self._aborted_active: bool = False
        self._retired_block_ids: set[str] = set()

        self._last_playback_end_ms: Optional[int] = None
        self.history: list[PlaybackOutcome] = []
        self.ignored_finished_events: int = 0
        self.watchdog_timeouts: int = 0
        self.fallback_count: int = 0
        self.max_silence_ms: int = 0
        self.total_dead_air_ms: int = 0
        self.last_tts_latency_ms: float = 0.0

        self.stage.set_playback_finished_callback(self.on_playback_finished)

    # ------------------------------------------------------------------ inspection helpers
    @property
    def active_block(self) -> Optional[TimelineBlock]:
        return self._active_block

    @property
    def queued_count(self) -> int:
        return len(self._queue)

    @property
    def prebuffer_ready_count(self) -> int:
        return sum(1 for entry in self._queue if entry.ready_block is not None)

    def is_prebuffered(self, block_id: str) -> bool:
        """True if `block_id` is in the lookahead queue and its TTS synthesis already completed."""
        return any(entry.spec.block_id == block_id and entry.ready_block is not None for entry in self._queue)

    def is_prebuffering(self, block_id: str) -> bool:
        """True if `block_id` is in the lookahead queue with synthesis running or completed."""
        return any(entry.spec.block_id == block_id and entry.synth_task is not None for entry in self._queue)

    # ------------------------------------------------------------------ fallback & degraded blocks
    def build_fallback_block(
        self,
        block_id: str,
        problem_id: Optional[str] = None,
        display_message: str = DEFAULT_FALLBACK_DISPLAY,
    ) -> TimelineBlock:
        """Build an instant zero-API pre-verified SAFE_FALLBACK waiting TimelineBlock."""
        return TimelineBlock(
            block_id=block_id,
            state="SAFE_FALLBACK",
            problem_id=problem_id,
            display_text=display_message,
            tts_text=self._fallback_tts_text,
            **self._fallback_sound(),
            avatar_mood="thinking",
            board_actions=[
                board_show_fallback(message=display_message, offset_ms=0),
                avatar_set_state("thinking", offset_ms=0),
            ],
        )

    def _fallback_sound(self) -> dict[str, Any]:
        sound = self.fallback_audio
        return {
            "audio_url": sound.audio_url if sound else DEFAULT_FALLBACK_AUDIO_URL,
            "duration_ms": sound.duration_ms if sound else DEFAULT_FALLBACK_DURATION_MS,
        }

    def _build_degraded_content_block(self, spec: BlockSpec) -> TimelineBlock:
        """Preserve the step's `display_text` and `board_actions` when all TTS retries fail."""
        raw_speech = spec.speech_text if spec.speech_text is not None else spec.display_text
        try:
            safe_tts = prepare_tts_text(raw_speech)
        except Exception:
            safe_tts = self._fallback_tts_text
        return TimelineBlock(
            block_id=spec.block_id,
            state=spec.state,
            problem_id=spec.problem_id,
            display_text=spec.display_text,
            tts_text=safe_tts,
            **self._fallback_sound(),
            avatar_mood=spec.avatar_mood,
            board_actions=list(spec.board_actions),
        )

    # ------------------------------------------------------------------ stage ack handling
    def on_playback_finished(self, block_id: str) -> bool:
        """Handle BLOCK_PLAYBACK_FINISHED from /stage. Returns True only for the first ack of active block."""
        if not block_id or block_id in self._retired_block_ids:
            self.ignored_finished_events += 1
            return False
        if self._active_block is None or self._active_block.block_id != block_id:
            self.ignored_finished_events += 1
            return False
        self._retired_block_ids.add(block_id)
        if self._active_finished_event is not None:
            self._active_finished_event.set()
        return True

    # ------------------------------------------------------------------ prebuffer pipeline
    def enqueue(self, spec: BlockSpec) -> None:
        """Append a BlockSpec and start lookahead TTS synthesis if within `prebuffer_size`."""
        entry = _PrebufferEntry(spec=spec, enqueued_at_ms=self.clock.now_ms())
        self._queue.append(entry)
        self._ensure_prebuffer_tasks()

    def enqueue_many(self, specs: Sequence[BlockSpec]) -> None:
        for spec in specs:
            self._queue.append(_PrebufferEntry(spec=spec, enqueued_at_ms=self.clock.now_ms()))
        self._ensure_prebuffer_tasks()

    def _ensure_prebuffer_tasks(self) -> None:
        for idx, entry in enumerate(self._queue):
            if idx >= self.prebuffer_size:
                break
            if entry.synth_task is None:
                task = asyncio.create_task(self._synthesize_entry(entry))
                entry.synth_task = task
                self._bg_tasks.add(task)
                task.add_done_callback(self._bg_tasks.discard)

    async def _attempt_tts(
        self,
        spec: BlockSpec,
        timeout_ms: int,
    ) -> tuple[Optional[TimelineBlock], Optional[str], float]:
        """Run a single bounded TTS attempt for `spec`. Never raises normal TTS/timeout errors."""
        raw_speech = spec.speech_text if spec.speech_text is not None else spec.display_text
        started_ms = self.clock.now_ms()
        try:
            tts_res: TTSResult = await self.clock.wait_for(
                self.tts.synthesize(spec.block_id, raw_speech),
                timeout=max(0.05, timeout_ms / 1000.0),
            )
            self.last_tts_latency_ms = tts_res.latency_ms
            block = TimelineBlock(
                block_id=spec.block_id,
                state=spec.state,
                problem_id=spec.problem_id,
                display_text=spec.display_text,
                tts_text=tts_res.tts_text,
                audio_url=tts_res.audio_url,
                duration_ms=tts_res.duration_ms,
                avatar_mood=spec.avatar_mood,
                board_actions=list(spec.board_actions),
            )
            return block, None, tts_res.latency_ms
        except asyncio.CancelledError:
            raise
        except asyncio.TimeoutError:
            elapsed = float(max(0, self.clock.now_ms() - started_ms))
            self.last_tts_latency_ms = elapsed
            return None, f"tts_timeout_after_{timeout_ms}ms", elapsed
        except Exception as exc:
            elapsed = float(max(0, self.clock.now_ms() - started_ms))
            self.last_tts_latency_ms = elapsed
            return None, f"tts_error:{type(exc).__name__}:{exc}", elapsed

    async def _synthesize_entry(self, entry: _PrebufferEntry) -> None:
        """Initial background lookahead attempt for `entry`."""
        entry.attempts_used += 1
        block, err, latency_ms = await self._attempt_tts(
            entry.spec, PATIENT_TIMEOUT_MS if self.fillers else self.tts_timeout_ms
        )
        entry.tts_latency_ms = latency_ms
        if block is not None:
            entry.ready_block = block
            entry.last_error = None
        else:
            entry.last_error = err

    def _record_fallback_trigger(self, block_id: str, reason: str) -> None:
        self.fallback_count += 1
        if self.on_tts_fallback is not None:
            self.on_tts_fallback(block_id, reason)

    # ------------------------------------------------------------------ playback loop
    async def play_next(self) -> Optional[PlaybackOutcome]:
        """Pop the head block, pre-buffer N+1, and play N (with fallback interlude + TTS retries if needed)."""
        if not self._queue:
            return None

        silence_anchor_ms = (
            self._last_playback_end_ms if self._last_playback_end_ms is not None else self.clock.now_ms()
        )
        entry = self._queue.popleft()
        # Immediately kick off pre-buffering for block N+1 (now at the head of _queue)
        self._ensure_prebuffer_tasks()

        if entry.synth_task is None:
            task = asyncio.create_task(self._synthesize_entry(entry))
            entry.synth_task = task
            self._bg_tasks.add(task)
            task.add_done_callback(self._bg_tasks.discard)

        if self.fillers:
            interrupted, silence_anchor_ms = await self._cover_slow_voice(entry, silence_anchor_ms)
            if interrupted is not None:
                return interrupted
        elif not entry.synth_task.done():
            elapsed_silence_ms = max(0, self.clock.now_ms() - silence_anchor_ms)
            remaining_budget_ms = max(50, self.max_dead_air_ms - 250 - elapsed_silence_ms)
            try:
                await self.clock.wait_for(
                    entry.synth_task,
                    timeout=remaining_budget_ms / 1000.0,
                    cancel_on_timeout=True,
                )
            except asyncio.TimeoutError:
                await asyncio.gather(entry.synth_task, return_exceptions=True)
                if entry.ready_block is None and entry.last_error is None:
                    entry.last_error = f"dead_air_guard_{remaining_budget_ms}ms"

        # Fast path: attempt 1 succeeded within the 3-second budget
        if entry.ready_block is not None:
            return await self._push_and_await(
                block=entry.ready_block,
                used_fallback=False,
                fallback_reason=None,
                tts_latency_ms=entry.tts_latency_ms,
                silence_anchor_ms=silence_anchor_ms,
                attempts_used=max(1, entry.attempts_used),
                interlude_fallbacks=0,
            )

        # Slow/error path: play SAFE_FALLBACK interlude immediately (< 3s silence) while retrying TTS
        interludes_played = 0
        first_failure_reason = entry.last_error or "tts_unavailable"
        self._record_fallback_trigger(entry.spec.block_id, first_failure_reason)

        while entry.ready_block is None and entry.attempts_used < self.max_tts_attempts:
            interludes_played += 1
            fb_block = self.build_fallback_block(
                block_id=f"{entry.spec.block_id}__fb_{interludes_played}",
                problem_id=entry.spec.problem_id,
            )
            entry.attempts_used += 1
            retry_task = asyncio.create_task(self._attempt_tts(entry.spec, self.tts_timeout_ms))
            self._bg_tasks.add(retry_task)
            retry_task.add_done_callback(self._bg_tasks.discard)

            fb_outcome = await self._push_and_await(
                block=fb_block,
                used_fallback=True,
                fallback_reason=entry.last_error,
                tts_latency_ms=entry.tts_latency_ms,
                silence_anchor_ms=silence_anchor_ms,
                attempts_used=entry.attempts_used - 1,
                interlude_fallbacks=interludes_played,
            )
            if fb_outcome.finish_reason == "aborted":
                if not retry_task.done():
                    retry_task.cancel()
                await asyncio.gather(retry_task, return_exceptions=True)
                return fb_outcome

            # Fallback interlude just finished so silence resets to now
            silence_anchor_ms = self._last_playback_end_ms or self.clock.now_ms()
            if not retry_task.done():
                post_fb_budget_ms = max(50, self.max_dead_air_ms - 300)
                try:
                    await self.clock.wait_for(
                        retry_task,
                        timeout=post_fb_budget_ms / 1000.0,
                        cancel_on_timeout=True,
                    )
                except asyncio.TimeoutError:
                    await asyncio.gather(retry_task, return_exceptions=True)
                    entry.last_error = f"retry_timeout_after_{post_fb_budget_ms}ms"

            if retry_task.done() and not retry_task.cancelled():
                cand_block, cand_err, cand_lat = retry_task.result()
                entry.tts_latency_ms = cand_lat
                if cand_block is not None:
                    entry.ready_block = cand_block
                    entry.last_error = None
                else:
                    entry.last_error = cand_err

        # If a retry succeeded, play the full genuine block!
        if entry.ready_block is not None:
            return await self._push_and_await(
                block=entry.ready_block,
                used_fallback=False,
                fallback_reason=None,
                tts_latency_ms=entry.tts_latency_ms,
                silence_anchor_ms=silence_anchor_ms,
                attempts_used=entry.attempts_used,
                interlude_fallbacks=interludes_played,
            )

        # If max_tts_attempts == 1 (no retry loop executed), still air no more than degraded block directly;
        # when retries were exhausted, push the target block keeping display_text and board_actions intact!
        degraded_block = self._build_degraded_content_block(entry.spec)
        return await self._push_and_await(
            block=degraded_block,
            used_fallback=True,
            fallback_reason=entry.last_error or first_failure_reason,
            tts_latency_ms=entry.tts_latency_ms,
            silence_anchor_ms=silence_anchor_ms,
            attempts_used=max(1, entry.attempts_used),
            interlude_fallbacks=interludes_played,
        )

    async def _cover_slow_voice(
        self, entry: _PrebufferEntry, silence_anchor_ms: int
    ) -> tuple[Optional[PlaybackOutcome], int]:
        """Air fillers until `entry` is synthesized. Returns (outcome if aborted, new silence anchor)."""
        task, aborts = entry.synth_task, self._aborts
        assert task is not None
        waited = 0
        while not task.done():
            silence_ms = self.clock.now_ms() - silence_anchor_ms
            try:
                await self.clock.wait_for(
                    task, max(50, self.max_dead_air_ms - 250 - silence_ms) / 1000.0, cancel_on_timeout=False
                )
            except asyncio.TimeoutError:
                pass
            if task.done() and self._aborts == aborts:
                break
            sound = self.fillers[self._fillers_said % len(self.fillers)]
            filler = TimelineBlock(
                block_id=f"{entry.spec.block_id}__wait_{waited + 1}",
                state=entry.spec.state,
                problem_id=entry.spec.problem_id,
                display_text=sound.tts_text,
                tts_text=sound.tts_text,
                audio_url=sound.audio_url,
                duration_ms=sound.duration_ms,
                avatar_mood="thinking",
            )
            if self._aborts == aborts:
                waited += 1
                self._fillers_said += 1
                if waited == 1:
                    self._record_fallback_trigger(entry.spec.block_id, "slow_voice")
                outcome = await self._push_and_await(
                    block=filler,
                    used_fallback=True,
                    fallback_reason="slow_voice",
                    tts_latency_ms=0.0,
                    silence_anchor_ms=silence_anchor_ms,
                    interlude_fallbacks=waited,
                )
                silence_anchor_ms = outcome.finished_at_ms
            else:  # skipped or muted during the silent wait: nothing of this block may air
                now = self.clock.now_ms()
                outcome = PlaybackOutcome(filler, True, "slow_voice", "aborted", now, now, 0, 0.0)
            if outcome.finish_reason == "aborted":
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                return outcome, silence_anchor_ms
        return None, silence_anchor_ms

    async def play_one(self, spec: BlockSpec) -> PlaybackOutcome:
        """Synthesize and play a single immediate block (such as an injected announcement)."""
        entry = _PrebufferEntry(spec=spec, enqueued_at_ms=self.clock.now_ms())
        self._queue.appendleft(entry)
        self._ensure_prebuffer_tasks()
        outcome = await self.play_next()
        assert outcome is not None
        return outcome

    async def play_prebuilt_fallback(
        self,
        block_id: str,
        problem_id: Optional[str] = None,
        display_message: str = DEFAULT_FALLBACK_DISPLAY,
    ) -> TimelineBlock:
        """Push a pre-built SAFE_FALLBACK block immediately onto /stage without awaiting playback end."""
        block = self.build_fallback_block(
            block_id=block_id,
            problem_id=problem_id,
            display_message=display_message,
        ).model_copy(update={"audio_url": DEFAULT_FALLBACK_AUDIO_URL, "duration_ms": DEFAULT_FALLBACK_DURATION_MS})
        await self.stage.push_block(block)  # the operator muted the show: no spoken fallback here
        self._last_playback_end_ms = self.clock.now_ms()
        return block

    async def play_sequence(
        self,
        specs: Sequence[BlockSpec],
        on_before_block: Optional[Callable[[int, BlockSpec], Awaitable[bool]]] = None,
        on_after_block: Optional[Callable[[int, PlaybackOutcome], Awaitable[bool]]] = None,
    ) -> list[PlaybackOutcome]:
        """Enqueue `specs` with lookahead pre-buffering and play sequentially with break-point hooks."""
        if not specs:
            return []
        self.enqueue_many(specs)
        outcomes: list[PlaybackOutcome] = []
        for idx, spec in enumerate(specs):
            if on_before_block is not None:
                keep_going = await on_before_block(idx, spec)
                if not keep_going:
                    await self.clear_queue()
                    break
            outcome = await self.play_next()
            if outcome is None:
                break
            outcomes.append(outcome)
            if outcome.finish_reason == "aborted":
                await self.clear_queue()
                break
            if on_after_block is not None:
                keep_going = await on_after_block(idx, outcome)
                if not keep_going:
                    await self.clear_queue()
                    break
        return outcomes

    async def _push_and_await(
        self,
        block: TimelineBlock,
        used_fallback: bool,
        fallback_reason: Optional[str],
        tts_latency_ms: float,
        silence_anchor_ms: int,
        attempts_used: int = 1,
        interlude_fallbacks: int = 0,
    ) -> PlaybackOutcome:
        pushed_ms = self.clock.now_ms()
        silence_ms = max(0, pushed_ms - silence_anchor_ms)
        if silence_ms > self.max_silence_ms:
            self.max_silence_ms = silence_ms
        if silence_ms > self.max_dead_air_ms:
            self.total_dead_air_ms += silence_ms - self.max_dead_air_ms

        done_event = asyncio.Event()
        self._active_block = block
        self._active_finished_event = done_event
        self._aborted_active = False

        await self.stage.push_block(block)

        watchdog_sec = (block.duration_ms + self.playback_grace_ms) / 1000.0
        finish_reason: FinishReason = "playback_finished"
        try:
            await self.clock.wait_for(done_event.wait(), timeout=watchdog_sec)
            if self._aborted_active:
                finish_reason = "aborted"
        except asyncio.TimeoutError:
            self.watchdog_timeouts += 1
            self._retired_block_ids.add(block.block_id)
            finish_reason = "watchdog_timeout"
        finally:
            self._active_block = None
            self._active_finished_event = None

        finished_ms = self.clock.now_ms()
        self._last_playback_end_ms = finished_ms
        outcome = PlaybackOutcome(
            block=block,
            used_fallback=used_fallback,
            fallback_reason=fallback_reason,
            finish_reason=finish_reason,
            pushed_at_ms=pushed_ms,
            finished_at_ms=finished_ms,
            silence_before_push_ms=silence_ms,
            tts_latency_ms=tts_latency_ms,
            attempts_used=attempts_used,
            interlude_fallbacks=interlude_fallbacks,
        )
        self.history.append(outcome)
        return outcome

    # ------------------------------------------------------------------ cancellation & cleanup
    async def clear_queue(self) -> None:
        """Cancel and discard all pending pre-buffer tasks in the queue."""
        tasks: list[asyncio.Task[None]] = []
        while self._queue:
            entry = self._queue.popleft()
            if entry.synth_task is not None and not entry.synth_task.done():
                entry.synth_task.cancel()
                tasks.append(entry.synth_task)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def abort_current_and_clear(self, mute_stage: bool = True) -> None:
        """Interrupt current playback immediately (EMERGENCY MUTE or SKIP) and clear pre-buffer."""
        self._aborts += 1
        await self.clear_queue()
        if self._active_block is not None:
            self._retired_block_ids.add(self._active_block.block_id)
            self._aborted_active = True
            if self._active_finished_event is not None:
                self._active_finished_event.set()
        if mute_stage:
            await self.stage.mute()

    def reset_silence_anchor(self) -> None:
        """Reset silence tracking after intentional pauses or poll countdown waits."""
        self._last_playback_end_ms = self.clock.now_ms()

    async def close(self) -> None:
        """Cleanly cancel every background pre-buffer task."""
        await self.abort_current_and_clear(mute_stage=False)
        remaining = list(self._bg_tasks)
        for task in remaining:
            task.cancel()
        if remaining:
            await asyncio.gather(*remaining, return_exceptions=True)
        self._bg_tasks.clear()
