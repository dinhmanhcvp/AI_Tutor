"""CLI simulation runner: executes a full 2-problem livestream on VirtualClock in < 30s.

Usage:
    python backend/run_simulation.py
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.adapters.chat.mock_sim import MockChatSimulator  # noqa: E402
from app.adapters.llm.mock_llm import MockLLMAdapter  # noqa: E402
from app.adapters.stage.mock_stage import SimulatedStage  # noqa: E402
from app.adapters.tts.mock_tts import MockTTSAdapter  # noqa: E402
from app.agents.tutor_persona_agent import TutorPersonaAgent  # noqa: E402
from app.agents.verifier_agent import VerifierAgent  # noqa: E402
from app.core.clock import VirtualClock  # noqa: E402
from app.core.comment_triage import CommentTriageEngine  # noqa: E402
from app.core.state_machine import TransitionRecord  # noqa: E402
from app.core.stream_harness import SessionSummary, StreamHarness  # noqa: E402
from app.schemas.problem import ProblemBank  # noqa: E402
from app.schemas.timeline import FORBIDDEN_TTS_CHARS  # noqa: E402
from app.tools.sympy_sandbox import SymPySandboxTool  # noqa: E402

DEFAULT_BANK_PATH = BACKEND_DIR / "data" / "problem_bank_sample.json"


def run_livestream_simulation(
    num_problems: int = 2,
    seed: int = 42,
    comments_per_minute: float = 120.0,
    poll_duration_sec: int = 45,
    quiet: bool = False,
) -> SessionSummary:
    """Run an end-to-end virtual-clock livestream simulation and print transition logs & stats."""
    bank = ProblemBank.model_validate_json(DEFAULT_BANK_PATH.read_text(encoding="utf-8"))
    if num_problems < 1 or num_problems > len(bank.problems):
        raise ValueError(f"num_problems must be between 1 and {len(bank.problems)}")
    problems = bank.problems[:num_problems]

    clock = VirtualClock(start_ms=0)
    stage = SimulatedStage(clock=clock, seed=seed)
    tts = MockTTSAdapter(clock=clock, latency_sec=0.12, seed=seed)
    chat = MockChatSimulator(
        clock=clock,
        comments_per_minute=comments_per_minute,
        ratios=(0.60, 0.20, 0.10, 0.10),
        seed=seed,
    )
    llm = MockLLMAdapter()
    triage = CommentTriageEngine(sqlite_db_path=":memory:", llm_adapter=llm)
    sandbox = SymPySandboxTool(timeout_sec=2.0)
    verifier = VerifierAgent(sandbox=sandbox, clock=clock, triage_engine=triage)
    tutor = TutorPersonaAgent(llm_adapter=llm)

    def _on_transition(rec: TransitionRecord) -> None:
        if not quiet:
            t_sec = rec.at_ms / 1000.0
            prob_tag = f"Q{rec.problem_index + 1}:{problems[rec.problem_index].problem_id}"
            print(
                f"[virtual {t_sec:6.1f}s] [{prob_tag}] "
                f"{rec.from_state.value} -> {rec.to_state.value} ({rec.trigger})"
            )

    harness = StreamHarness(
        problems=problems,
        clock=clock,
        chat_adapter=chat,
        tts_adapter=tts,
        stage_sink=stage,
        triage_engine=triage,
        verifier_agent=verifier,
        tutor_agent=tutor,
        poll_duration_sec=poll_duration_sec,
        triage_interval_sec=2.5,
        on_state_change=_on_transition,
    )

    if not quiet:
        print(
            f"=== AI LIVESTREAM TUTOR SIMULATION START "
            f"(problems={num_problems}, cpm={comments_per_minute:.0f}, seed={seed}) ==="
        )

    try:
        summary = asyncio.run(clock.run(harness.run()))
        # Sanity invariant checks on pushed TimelineBlocks
        for _, blk in stage.record.pushed_blocks:
            leaked = [ch for ch in FORBIDDEN_TTS_CHARS if ch in blk.tts_text]
            if leaked:
                raise RuntimeError(f"LaTeX leaked into stage block {blk.block_id}: {leaked}")
    finally:
        triage.close()
        sandbox.close()

    if not quiet:
        _print_summary(summary, problems)

    return summary


def _print_summary(summary: SessionSummary, problems: list[object]) -> None:
    print("\n=== SIMULATION SUMMARY & TELEMETRY ===")
    print(f"Session ID              : {summary.session_id}")
    print(f"Problems completed      : {summary.problems_completed}/{len(problems)}")
    print(f"Virtual stream duration : {summary.virtual_elapsed_sec:.1f}s")
    print(f"Wall-clock runtime      : {summary.wall_elapsed_sec:.3f}s (target < 30.0s)")
    print(f"FSM transitions         : {len(summary.transitions)}")
    print(f"TimelineBlocks played   : {summary.blocks_played}")
    print(
        f"Audio resilience        : max_silence={summary.max_silence_ms}ms, "
        f"dead_air={summary.total_dead_air_ms}ms, fallbacks={summary.tts_fallbacks}, "
        f"watchdog_timeouts={summary.watchdog_timeouts}"
    )
    print(f"Total comments ingested : {summary.total_comments_ingested}")
    print(f"Triaged intent counts   : {summary.intent_counts}")
    print(
        f"Q&A & SQLite queues     : clusters_answered={summary.clusters_answered}, "
        f"mentor_queue={summary.sqlite_mentor_queue_count}, "
        f"moderation_log={summary.sqlite_moderation_log_count}"
    )
    for pid, snap in summary.poll_snapshots.items():
        print(
            f"Poll [{pid}]    : total_unique_voters={snap.total_votes}, "
            f"counts={snap.counts}, pct={snap.percentages}"
        )
    print("=== SIMULATION COMPLETED CLEANLY ===")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run offline AI Livestream Tutor simulation.")
    parser.add_argument("--problems", type=int, default=2, help="Number of problems to simulate (default: 2)")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    parser.add_argument("--cpm", type=float, default=120.0, help="Simulated comments per minute")
    parser.add_argument("--poll-sec", type=int, default=45, help="Poll countdown duration per problem (seconds)")
    return parser.parse_args()


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
    args = _parse_args()
    summary = run_livestream_simulation(
        num_problems=args.problems,
        seed=args.seed,
        comments_per_minute=args.cpm,
        poll_duration_sec=args.poll_sec,
    )
    if summary.problems_completed != args.problems:
        print(f"ERROR: expected {args.problems} problems completed, got {summary.problems_completed}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
