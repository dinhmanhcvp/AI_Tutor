"""Unit and VirtualClock behavioral tests for StreamDirectorFSM (tasks/core-p2.md item 1)."""

from __future__ import annotations

import asyncio
from typing import get_args

import pytest

from app.adapters.chat.mock_sim import MockChatSimulator
from app.adapters.llm.mock_llm import MockLLMAdapter
from app.adapters.stage.mock_stage import SimulatedStage
from app.adapters.tts.mock_tts import MockTTSAdapter
from app.agents.tutor_persona_agent import TutorPersonaAgent
from app.agents.verifier_agent import VerifierAgent
from app.core.clock import VirtualClock
from app.core.comment_triage import CommentTriageEngine
from app.core.state_machine import (
    PLAYING_STATES,
    TRANSITIONS,
    InvalidTransitionError,
    StreamDirectorFSM,
    StreamState,
)
from app.core.stream_harness import StreamHarness
from app.schemas.problem import ProblemBank
from app.schemas.timeline import FSMState
from app.schemas.ws_events import OperatorCommandPayload
from app.tools.sympy_sandbox import SymPySandboxTool


def test_fsm_has_all_10_states_plus_outro_summary() -> None:
    expected = {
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
    }
    assert {s.value for s in StreamState} == expected
    assert {s.value for s in StreamState} == set(get_args(FSMState))
    assert len(PLAYING_STATES) == 9
    assert StreamState.IDLE not in PLAYING_STATES
    assert StreamState.SAFE_FALLBACK not in PLAYING_STATES


def test_happy_path_two_problems_reaches_outro_and_idle() -> None:
    now = 0
    fsm = StreamDirectorFSM(total_problems=2, now_ms=lambda: now)
    assert fsm.state == StreamState.IDLE

    visited: list[tuple[StreamState, int]] = []
    fsm.add_listener(lambda rec: visited.append((rec.to_state, rec.problem_index)))

    fsm.start()
    while not fsm.session_finished:
        now += 1000
        fsm.advance()

    assert fsm.state == StreamState.IDLE
    assert fsm.session_finished is True
    assert visited == [
        (StreamState.INTRO_HOOK, 0),
        (StreamState.PRESENT_PROBLEM, 0),
        (StreamState.COUNTDOWN_POLL, 0),
        (StreamState.REVEAL_TRAP_AND_STATS, 0),
        (StreamState.STEP_BY_STEP_SOLUTION, 0),
        (StreamState.COMMENT_QA_WINDOW, 0),
        (StreamState.CONVERSION_CTA, 0),
        (StreamState.TRANSITION_OR_OUTRO, 0),
        (StreamState.PRESENT_PROBLEM, 1),
        (StreamState.COUNTDOWN_POLL, 1),
        (StreamState.REVEAL_TRAP_AND_STATS, 1),
        (StreamState.STEP_BY_STEP_SOLUTION, 1),
        (StreamState.COMMENT_QA_WINDOW, 1),
        (StreamState.CONVERSION_CTA, 1),
        (StreamState.TRANSITION_OR_OUTRO, 1),
        (StreamState.OUTRO_SUMMARY, 1),
        (StreamState.IDLE, 1),
    ]

    with pytest.raises(InvalidTransitionError):
        fsm.transition(StreamState.INTRO_HOOK)


def test_every_illegal_transition_raises_error() -> None:
    all_states = list(StreamState)
    for src in all_states:
        allowed = TRANSITIONS[src]
        for dst in all_states:
            if dst in allowed:
                continue
            fsm = StreamDirectorFSM(total_problems=2)
            # Position FSM directly at `src` to test the transition table cell `(src, dst)`
            fsm.state = src
            with pytest.raises(InvalidTransitionError):
                fsm.transition(dst)

    # Guard on TRANSITION_OR_OUTRO problem count branching
    fsm_two = StreamDirectorFSM(total_problems=2)
    fsm_two.state = StreamState.TRANSITION_OR_OUTRO
    fsm_two.problem_index = 0
    with pytest.raises(InvalidTransitionError):
        fsm_two.transition(StreamState.OUTRO_SUMMARY)

    fsm_last = StreamDirectorFSM(total_problems=1)
    fsm_last.state = StreamState.TRANSITION_OR_OUTRO
    fsm_last.problem_index = 0
    with pytest.raises(InvalidTransitionError):
        fsm_last.transition(StreamState.PRESENT_PROBLEM)


@pytest.mark.parametrize("playing_state", sorted(PLAYING_STATES, key=lambda s: s.value))
def test_emergency_fallback_and_exact_recovery_from_every_playing_state(
    playing_state: StreamState,
) -> None:
    fsm = StreamDirectorFSM(total_problems=3, now_ms=lambda: 12_500)
    fsm.start()
    # Drive naturally to `playing_state` on problem_index = 1 when applicable
    while fsm.problem_index < 1 and playing_state != StreamState.INTRO_HOOK:
        fsm.advance()
    if playing_state == StreamState.OUTRO_SUMMARY:
        while fsm.state != StreamState.OUTRO_SUMMARY:
            fsm.advance()
    else:
        while fsm.state != playing_state:
            fsm.advance()

    saved_problem_idx = fsm.problem_index
    fsm.cursor = 2

    rec_fb = fsm.emergency_fallback(reason="tts_api_down")
    assert rec_fb.from_state == playing_state
    assert rec_fb.to_state == StreamState.SAFE_FALLBACK
    assert fsm.state == StreamState.SAFE_FALLBACK
    assert fsm.resume_point is not None
    assert fsm.resume_point.state == playing_state
    assert fsm.resume_point.problem_index == saved_problem_idx
    assert fsm.resume_point.cursor == 2

    # Normal transitions from SAFE_FALLBACK are blocked; only recover() may exit
    with pytest.raises(InvalidTransitionError):
        fsm.next_state()
    with pytest.raises(InvalidTransitionError):
        fsm.emergency_fallback(reason="double_fallback")

    rec_ok = fsm.recover()
    assert rec_ok.from_state == StreamState.SAFE_FALLBACK
    assert rec_ok.to_state == playing_state
    assert fsm.state == playing_state
    assert fsm.problem_index == saved_problem_idx
    assert fsm.cursor == 2
    assert fsm.resume_point is None


def test_emergency_fallback_rejected_when_idle_and_recover_rejected_when_normal() -> None:
    fsm = StreamDirectorFSM(total_problems=1)
    with pytest.raises(InvalidTransitionError):
        fsm.emergency_fallback("not_started")
    fsm.start()
    with pytest.raises(InvalidTransitionError):
        fsm.recover()


def test_pause_resume_skip_and_announcement_queue_unit() -> None:
    fsm = StreamDirectorFSM(total_problems=1)
    with pytest.raises(InvalidTransitionError):
        fsm.request_pause()
    with pytest.raises(InvalidTransitionError):
        fsm.request_skip()

    fsm.start()
    assert fsm.state == StreamState.INTRO_HOOK

    # Pause takes effect only when apply_pending_pause() is called at a break point
    fsm.apply_operator_command(OperatorCommandPayload(command="PAUSE"))
    assert fsm.pause_requested is True
    assert fsm.is_paused is False

    assert fsm.apply_pending_pause() is True
    assert fsm.is_paused is True
    assert fsm.pause_requested is False

    # Transitions are blocked while paused
    with pytest.raises(InvalidTransitionError):
        fsm.advance()

    fsm.apply_operator_command(OperatorCommandPayload(command="RESUME"))
    assert fsm.is_paused is False
    fsm.advance()
    assert fsm.state == StreamState.PRESENT_PROBLEM

    with pytest.raises(InvalidTransitionError):
        fsm.resume()

    # Announcements preserve FIFO order and validate text
    with pytest.raises(ValueError):
        fsm.inject_announcement("   ")
    fsm.apply_operator_command(
        OperatorCommandPayload(command="INJECT_ANNOUNCEMENT", text="Nhắc các em tải file đề PDF")
    )
    fsm.inject_announcement("Còn 5 phút cuối mở đơn kèm 1:1")
    assert fsm.pending_announcements == 2
    assert fsm.pop_announcement() == "Nhắc các em tải file đề PDF"
    assert fsm.pop_announcement() == "Còn 5 phút cuối mở đơn kèm 1:1"
    assert fsm.pop_announcement() is None


def test_harness_pause_after_current_sentence_inject_announcement_and_skip_in_virtual_time(
    sample_problem_bank: ProblemBank,
    sympy_sandbox: SymPySandboxTool,
) -> None:
    async def _scenario() -> None:
        clock = VirtualClock(start_ms=0)

        async def _drive() -> None:
            stage = SimulatedStage(clock=clock, seed=7)
            tts = MockTTSAdapter(clock=clock, latency_sec=0.05, seed=7)
            chat = MockChatSimulator(clock=clock, comments_per_minute=60.0, seed=7)
            triage = CommentTriageEngine(sqlite_db_path=":memory:")
            verifier = VerifierAgent(sandbox=sympy_sandbox, clock=clock, triage_engine=triage)
            tutor = TutorPersonaAgent()

            harness = StreamHarness(
                problems=[sample_problem_bank.problems[0]],
                clock=clock,
                chat_adapter=chat,
                tts_adapter=tts,
                stage_sink=stage,
                triage_engine=triage,
                verifier_agent=verifier,
                tutor_agent=tutor,
                poll_duration_sec=45,
            )

            events_log: list[tuple[str, int]] = []

            async def _operator_actions() -> None:
                # Wait until INTRO_HOOK block starts playing on stage, then request PAUSE + ANNOUNCEMENT
                while not stage.record.pushed_blocks:
                    await clock.sleep(0.05)
                _, intro_blk = stage.record.pushed_blocks[0]
                assert intro_blk.state == "INTRO_HOOK"
                harness.pause()
                harness.inject_announcement("Chào các bạn mới vào phòng live nhé")

                # Advance halfway through intro_blk: must STILL be playing, not cut off early
                await clock.sleep((intro_blk.duration_ms / 1000.0) * 0.5)
                assert len(stage.record.pushed_blocks) == 1

                # Wait past end of intro_blk + 10s: stream must remain paused at the break point
                await clock.sleep((intro_blk.duration_ms / 1000.0) * 0.5 + 10.0)
                assert harness.fsm.is_paused is True
                assert len(stage.record.pushed_blocks) == 1
                events_log.append(("paused_verified_at", clock.now_ms()))

                # Resume -> queued announcement plays at the break point before PRESENT_PROBLEM
                harness.resume()
                while not any(b.block_id.startswith("blk_announcement_") for _, b in stage.record.pushed_blocks):
                    await clock.sleep(0.1)

                # Wait until COUNTDOWN_POLL begins, then SKIP after 3s instead of waiting 45s
                while harness.fsm.state != StreamState.COUNTDOWN_POLL:
                    await clock.sleep(0.2)
                poll_entered_ms = clock.now_ms()
                await clock.sleep(3.0)
                await harness.skip()
                await clock.sleep(0.2)
                assert harness.fsm.state != StreamState.COUNTDOWN_POLL
                assert (clock.now_ms() - poll_entered_ms) < 10_000

                # Wait until STEP_BY_STEP_SOLUTION reaches step 2 (s2), trigger EMERGENCY_FALLBACK, then recover
                while not any(b.block_id.endswith("_s2") for _, b in stage.record.pushed_blocks):
                    await clock.sleep(0.2)
                await clock.sleep(0.5)
                await harness.trigger_emergency_fallback("network_jitter")
                assert harness.fsm.state == StreamState.SAFE_FALLBACK
                await clock.sleep(5.0)
                await harness.recover_from_fallback()
                assert harness.fsm.state == StreamState.STEP_BY_STEP_SOLUTION

            op_task = asyncio.create_task(_operator_actions())
            try:
                summary = await harness.run()
                await op_task
            finally:
                if not op_task.done():
                    op_task.cancel()
                    await asyncio.gather(op_task, return_exceptions=True)
                triage.close()

            assert events_log
            assert summary.problems_completed == 1
            assert summary.announcements_played == 1
            pushed_ids = [b.block_id for _, b in stage.record.pushed_blocks]
            # Announcement aired right after intro_blk and before present_problem
            assert pushed_ids.index("blk_announcement_1") == 1
            assert pushed_ids[2].endswith("_present")
            # Step s3 played after recovering from SAFE_FALLBACK on s2
            assert any(bid.endswith("_s3") for bid in pushed_ids)

        await clock.run(_drive())

    asyncio.run(_scenario())


def test_pause_and_announcement_in_countdown_poll_seed_3_do_not_count_as_dead_air(
    sample_problem_bank: ProblemBank,
    sympy_sandbox: SymPySandboxTool,
) -> None:
    """Round 2 Bug #6 regression: pressing PAUSE for 15s (and injecting an announcement) inside
    COUNTDOWN_POLL with seed=3 must never report paused/countdown seconds as max_silence_ms."""

    async def _scenario() -> None:
        clock = VirtualClock(start_ms=0)

        async def _drive() -> None:
            stage = SimulatedStage(clock=clock, seed=3)
            tts = MockTTSAdapter(clock=clock, latency_sec=0.05, seed=3)
            chat = MockChatSimulator(clock=clock, comments_per_minute=120.0, seed=3)
            triage = CommentTriageEngine(sqlite_db_path=":memory:")
            verifier = VerifierAgent(sandbox=sympy_sandbox, clock=clock, triage_engine=triage)
            tutor = TutorPersonaAgent()
            harness = StreamHarness(
                problems=[sample_problem_bank.problems[0]],
                clock=clock,
                chat_adapter=chat,
                tts_adapter=tts,
                stage_sink=stage,
                triage_engine=triage,
                verifier_agent=verifier,
                tutor_agent=tutor,
                poll_duration_sec=45,
            )

            async def _operator_pause_in_poll() -> None:
                while harness.fsm.state != StreamState.COUNTDOWN_POLL:
                    await clock.sleep(0.2)
                # Let 5s of poll countdown run, then PAUSE for 15s (previously caused 15_050ms!)
                await clock.sleep(5.0)
                harness.pause()
                await clock.sleep(0.1)
                assert harness.fsm.is_paused is True
                cursor_at_pause = harness.fsm.cursor
                await clock.sleep(15.0)
                assert harness.fsm.cursor == cursor_at_pause
                harness.inject_announcement("Các bạn nhớ đọc kỹ điều kiện căn thức nhé")
                harness.resume()

                # Also wait another 10s of silent countdown and inject a second announcement
                await clock.sleep(10.0)
                harness.inject_announcement("Còn ít giây cuối trước khi khóa bình chọn")

            op_task = asyncio.create_task(_operator_pause_in_poll())
            try:
                summary = await harness.run()
                await op_task
            finally:
                if not op_task.done():
                    op_task.cancel()
                    await asyncio.gather(op_task, return_exceptions=True)
                triage.close()

            assert summary.problems_completed == 1
            assert summary.announcements_played == 2
            assert summary.total_dead_air_ms == 0
            # Only actual TTS synthesis latency (50ms) should appear in max_silence_ms, never 15050ms!
            assert summary.max_silence_ms < 500

        await clock.run(_drive())

    asyncio.run(_scenario())
