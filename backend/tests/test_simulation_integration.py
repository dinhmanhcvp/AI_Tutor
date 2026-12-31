"""End-to-end simulation & dual-loop integration tests (tasks/core-p2.md items 4, 5, 6, 7)."""

from __future__ import annotations

import asyncio
import threading

from app.adapters.chat.mock_sim import MockChatSimulator
from app.adapters.llm.mock_llm import MockLLMAdapter
from app.adapters.stage.mock_stage import SimulatedStage
from app.adapters.tts.mock_tts import MockTTSAdapter
from app.agents.tutor_persona_agent import TutorPersonaAgent
from app.agents.verifier_agent import VerifierAgent
from app.core.clock import RealClock, VirtualClock
from app.core.comment_triage import CommentTriageEngine
from app.core.stream_harness import StreamHarness
from app.schemas.comment import RawChatComment
from app.schemas.problem import ProblemBank
from app.schemas.timeline import FORBIDDEN_TTS_CHARS
from app.tools.sympy_sandbox import SymPySandboxTool
from run_simulation import run_livestream_simulation


def test_mock_chat_simulator_120_cpm_exact_60_20_10_10_and_seed_reproducibility(
    sample_problem_bank: ProblemBank,
) -> None:
    prob = sample_problem_bank.problems[0]

    async def _scenario() -> None:
        clock1 = VirtualClock(start_ms=0)
        sim1 = MockChatSimulator(
            clock=clock1,
            comments_per_minute=120.0,
            ratios=(0.60, 0.20, 0.10, 0.10),
            seed=2026,
        )
        sim1.set_problem_context(prob, poll_open=True)

        async def _collect_60s(clock: VirtualClock, sim: MockChatSimulator) -> list[RawChatComment]:
            await sim.start()
            await clock.advance(60.0)
            comments = await sim.fetch_new_comments(max_items=500)
            await sim.stop()
            return comments

        batch1 = await _collect_60s(clock1, sim1)
        assert len(batch1) == 120
        assert sim1.generated_counts["POLL_VOTE"] == 72
        assert sim1.generated_counts["STEP_QUESTION"] == 24
        assert sim1.generated_counts["OFF_TOPIC_MATH"] == 12
        assert sim1.generated_counts["TROLL_OR_INJECTION"] == 12

        # Identical seed produces identical sequence; distinct seed differs
        clock2 = VirtualClock(start_ms=0)
        sim2 = MockChatSimulator(clock=clock2, comments_per_minute=120.0, seed=2026)
        sim2.set_problem_context(prob, poll_open=True)
        batch2 = await _collect_60s(clock2, sim2)
        assert [c.model_dump() for c in batch1] == [c.model_dump() for c in batch2]

        clock3 = VirtualClock(start_ms=0)
        sim3 = MockChatSimulator(clock=clock3, comments_per_minute=120.0, seed=9999)
        sim3.set_problem_context(prob, poll_open=True)
        batch3 = await _collect_60s(clock3, sim3)
        assert [c.raw_text for c in batch1] != [c.raw_text for c in batch3]

    asyncio.run(_scenario())


def test_poll_vote_deduplication_counts_only_latest_vote_per_user_for_current_problem(
    sample_problem_bank: ProblemBank,
) -> None:
    prob1, prob2 = sample_problem_bank.problems[0], sample_problem_bank.problems[1]
    triage = CommentTriageEngine(sqlite_db_path=":memory:")

    async def _scenario() -> None:
        triage.reset_poll(prob1.problem_id)
        votes_p1 = [
            RawChatComment(
                comment_id="v1",
                user_id="student_01",
                author_name="Minh Anh",
                raw_text="A",
                timestamp_ms=1000,
            ),
            RawChatComment(
                comment_id="v2",
                user_id="student_02",
                author_name="Quoc Bao",
                raw_text="em chon A",
                timestamp_ms=2000,
            ),
            RawChatComment(
                comment_id="v3",
                user_id="student_01",
                author_name="Minh Anh",
                raw_text="em chon C",
                timestamp_ms=3000,
            ),
            RawChatComment(
                comment_id="v4",
                user_id="student_01",
                author_name="Minh Anh",
                raw_text="chốt B nha thầy",
                timestamp_ms=4500,
            ),
        ]
        await triage.triage_batch(votes_p1, active_problem=prob1, poll_accepting_votes=True)
        snap1 = triage.get_poll_snapshot(prob1.problem_id)
        assert snap1.total_votes == 2
        assert snap1.counts == {"A": 1, "B": 1, "C": 0, "D": 0}

        # Once poll is locked, subsequent votes from the same or new user must not change counts
        triage.set_poll_locked(prob1.problem_id, True)
        await triage.triage_comment(
            RawChatComment(
                comment_id="v5_late",
                user_id="student_01",
                author_name="Minh Anh",
                raw_text="D",
                timestamp_ms=6000,
            ),
            active_problem=prob1,
            poll_accepting_votes=True,
        )
        assert triage.get_poll_snapshot(prob1.problem_id).counts == {"A": 1, "B": 1, "C": 0, "D": 0}

        # Moving to problem 2 isolates votes strictly to problem 2 while keeping problem 1 intact
        triage.reset_poll(prob2.problem_id)
        await triage.triage_batch(
            [
                RawChatComment(
                    comment_id="p2_v1",
                    user_id="student_01",
                    author_name="Minh Anh",
                    raw_text="A??",
                    timestamp_ms=10_000,
                ),
                RawChatComment(
                    comment_id="p2_v2",
                    user_id="student_01",
                    author_name="Minh Anh",
                    raw_text="đáp án C ạ",
                    timestamp_ms=12_000,
                ),
            ],
            active_problem=prob2,
            poll_accepting_votes=True,
        )
        snap2 = triage.get_poll_snapshot(prob2.problem_id)
        assert snap2.total_votes == 1
        assert snap2.counts == {"A": 0, "B": 0, "C": 1, "D": 0}
        assert triage.get_poll_snapshot(prob1.problem_id).counts == {"A": 1, "B": 1, "C": 0, "D": 0}

    try:
        asyncio.run(_scenario())
    finally:
        triage.close()


def test_full_two_problem_simulation_and_clean_asyncio_task_cancellation(
    sample_problem_bank: ProblemBank,
    sympy_sandbox: SymPySandboxTool,
) -> None:
    # 1. Verify CLI entrypoint runner completes 2 problems under 30s with full telemetry
    cli_summary = run_livestream_simulation(
        num_problems=2,
        seed=42,
        comments_per_minute=120.0,
        poll_duration_sec=45,
        quiet=True,
    )
    assert cli_summary.problems_completed == 2
    assert cli_summary.wall_elapsed_sec < 30.0
    assert cli_summary.total_dead_air_ms == 0
    assert cli_summary.max_silence_ms < 3000
    assert cli_summary.total_comments_ingested >= 800
    assert cli_summary.clusters_answered >= 2
    assert cli_summary.sqlite_mentor_queue_count > 0
    assert cli_summary.sqlite_moderation_log_count > 0
    assert set(cli_summary.poll_snapshots.keys()) == {
        sample_problem_bank.problems[0].problem_id,
        sample_problem_bank.problems[1].problem_id,
    }

    # 2. Verify zero lingering background asyncio tasks after normal end AND mid-session abort
    async def _check_clean_tasks_on_early_stop() -> None:
        clock = VirtualClock(start_ms=0)

        async def _drive() -> None:
            stage = SimulatedStage(clock=clock)
            tts = MockTTSAdapter(clock=clock, latency_sec=0.05)
            chat = MockChatSimulator(clock=clock, comments_per_minute=120.0, seed=19)
            triage = CommentTriageEngine(sqlite_db_path=":memory:")
            verifier = VerifierAgent(sandbox=sympy_sandbox, clock=clock, triage_engine=triage)
            tutor = TutorPersonaAgent(llm_adapter=MockLLMAdapter())
            harness = StreamHarness(
                problems=sample_problem_bank.problems[:2],
                clock=clock,
                chat_adapter=chat,
                tts_adapter=tts,
                stage_sink=stage,
                triage_engine=triage,
                verifier_agent=verifier,
                tutor_agent=tutor,
            )

            async def _stopper() -> None:
                await clock.sleep(35.0)
                await harness.request_end_session()

            stop_task = asyncio.create_task(_stopper())
            try:
                await harness.run()
                await stop_task
                for _, blk in stage.record.pushed_blocks:
                    assert not any(ch in blk.tts_text for ch in FORBIDDEN_TTS_CHARS)
            finally:
                triage.close()

            current = asyncio.current_task()
            # Exclude VirtualClock.run's outer driver wrapper; check zero harness tasks remain
            leaked_tasks = [
                t
                for t in asyncio.all_tasks()
                if t is not current
                and not t.done()
                and t.get_name().startswith("tutor-")
            ]
            assert leaked_tasks == []
            assert chat._producer_task is None
            assert len(stage._ack_tasks) == 0
            assert len(harness.choreographer._bg_tasks) == 0

        await clock.run(_drive())
        current_outer = asyncio.current_task()
        outer_alive = [t for t in asyncio.all_tasks() if t is not current_outer and not t.done()]
        assert outer_alive == []

    asyncio.run(_check_clean_tasks_on_early_stop())


def test_sympy_verification_runs_off_thread_without_blocking_event_loop(
    sample_problem_bank: ProblemBank,
    sympy_sandbox: SymPySandboxTool,
) -> None:
    prob = sample_problem_bank.problems[0]

    class _SlowSandboxProxy:
        """Wraps SymPySandboxTool with a thread barrier to prove event loop stays responsive."""

        def __init__(self, inner: SymPySandboxTool) -> None:
            self._inner = inner
            self.entered = threading.Event()
            self.release = threading.Event()

        def verify_sympy_check(self, check_expr: str, variable: str = "x"):
            self.entered.set()
            self.release.wait(timeout=2.0)
            return self._inner.verify_sympy_check(check_expr, variable)

    async def _scenario() -> None:
        proxy = _SlowSandboxProxy(sympy_sandbox)
        verifier = VerifierAgent(sandbox=proxy, clock=RealClock())  # type: ignore[arg-type]
        loop_ticks_while_sympy_busy = 0

        verify_task = asyncio.create_task(
            verifier.verify_problem_step(prob, prob.verified_steps[0])
        )
        # Spin event loop with zero-delay yields until worker thread enters blocking SymPy call,
        # then count concurrent coroutine turns while the worker thread is still blocked!
        while not proxy.entered.is_set():
            await asyncio.sleep(0)
        for _ in range(25):
            loop_ticks_while_sympy_busy += 1
            await asyncio.sleep(0)
        assert not verify_task.done()
        proxy.release.set()

        verdict = await verify_task
        assert verdict.sympy_verified is True
        assert loop_ticks_while_sympy_busy == 25

    asyncio.run(_scenario())


def test_tts_failure_rate_0_3_seed_4_preserves_all_6_solution_steps_in_order(
    sample_problem_bank: ProblemBank,
    sympy_sandbox: SymPySandboxTool,
) -> None:
    """Round 2 Bug #1 regression: under MockTTSAdapter(failure_rate=0.3, seed=4), all 6/6 steps
    across 2 problems must appear on the board in exact order with silence strictly < 3s."""
    problems = sample_problem_bank.problems[:2]

    async def _scenario() -> None:
        clock = VirtualClock(start_ms=0)

        async def _drive() -> None:
            stage = SimulatedStage(clock=clock, seed=4)
            tts = MockTTSAdapter(clock=clock, latency_sec=0.12, failure_rate=0.3, seed=4)
            chat = MockChatSimulator(clock=clock, comments_per_minute=120.0, seed=4)
            triage = CommentTriageEngine(sqlite_db_path=":memory:")
            verifier = VerifierAgent(sandbox=sympy_sandbox, clock=clock, triage_engine=triage)
            tutor = TutorPersonaAgent(llm_adapter=MockLLMAdapter())
            harness = StreamHarness(
                problems=problems,
                clock=clock,
                chat_adapter=chat,
                tts_adapter=tts,
                stage_sink=stage,
                triage_engine=triage,
                verifier_agent=verifier,
                tutor_agent=tutor,
                poll_duration_sec=45,
            )

            try:
                summary = await harness.run()
            finally:
                triage.close()

            assert summary.problems_completed == 2
            assert summary.tts_fallbacks > 0
            assert summary.max_silence_ms < 3000
            assert summary.total_dead_air_ms == 0

            rendered_steps = [
                (blk.problem_id, act.args["step_id"])
                for _, blk in stage.record.pushed_blocks
                for act in blk.board_actions
                if act.tool == "board_render_step"
            ]
            expected_steps = [
                (prob.problem_id, step.step_id)
                for prob in problems
                for step in prob.verified_steps
            ]
            assert len(expected_steps) == 6
            assert rendered_steps == expected_steps

        await clock.run(_drive())

    asyncio.run(_scenario())
