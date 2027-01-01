"""core-p3c: fewer LLM calls, no silence on a slow LLM, ingestion survives errors."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from app.adapters.chat.mock_sim import MockChatSimulator
from app.adapters.llm.base import LLMBudget
from app.adapters.llm.gemini_llm import GeminiLLMAdapter
from app.adapters.llm.mock_llm import MockLLMAdapter
from app.core.clock import VirtualClock
from app.core.comment_triage import CommentTriageEngine
from app.core.state_machine import StreamState
from tests.test_knowledge_qa import _close, _comment, _harness, _settings


class _CountingLLM(MockLLMAdapter):
    def __init__(self, clock: VirtualClock | None = None, delay: float = 0.0, reply: str | None = None) -> None:
        self.clock, self.delay, self.reply = clock, delay, reply
        self.batches: list[list[str]] = []
        self.generated = 0

    async def classify_batch(self, raw_texts, active_problem=None):
        self.batches.append(list(raw_texts))
        return await super().classify_batch(raw_texts, active_problem)

    async def generate_tutor_explanation(self, system_prompt, user_prompt, temperature=0.3):
        self.generated += 1
        text, metrics = await super().generate_tutor_explanation(system_prompt, user_prompt, temperature)
        if self.delay:
            await self.clock.sleep(self.delay)
        return self.reply or text, metrics


def test_repeats_are_classified_once_and_budget_exhaustion_goes_to_mentor(sample_problem_bank) -> None:
    problem = sample_problem_bank.problems[0]
    llm = _CountingLLM()
    triage = CommentTriageEngine(llm_adapter=llm)
    hard = "thầy ơi giải thích giúp em vì sao phải đặt điều kiện?"

    async def _run():
        await triage.triage_batch([_comment(hard, 1), _comment(hard, 2)], active_problem=problem)
        await triage.triage_batch([_comment(hard, 3)], active_problem=problem)
        triage.llm_budget = LLMBudget(lambda: 0, per_minute=0)
        return await triage.triage_batch([_comment("sao lại bình phương hai vế vậy ạ?", 4)], active_problem=problem)

    try:
        (late,) = asyncio.run(_run())
        assert [len(b) for b in llm.batches] == [1]
        assert late.classification.rejection_reason == "llm_unavailable: budget"
        assert len(triage.get_mentor_queue()) == 1
        copies = triage.get_all_clusters()
        copies[0].status = "SKIPPED"
        assert triage.get_all_clusters()[0].status != "SKIPPED"
    finally:
        triage.close()


def test_budget_reserves_a_share_for_narration() -> None:
    now = [0]
    budget = LLMBudget(lambda: now[0], per_minute=10, per_session=12)
    assert sum(budget.take(generation=False) for _ in range(20)) == 6
    assert sum(budget.take(generation=True) for _ in range(20)) == 4
    now[0] = 60_000
    assert sum(budget.take(generation=True) for _ in range(20)) == 2  # session cap


def test_batch_items_with_missing_or_repeated_index_are_unclassified() -> None:
    item = {"intent": "CHITCHAT", "is_safe": True, "sanitized_question": "q?", "confidence": 1.0}
    reply = {"items": [{"index": 0, **item}, {"index": 1, **item}, {"index": 1, **item}, {"index": 9, **item}]}

    def _respond(request: httpx.Request) -> httpx.Response:
        part = {"finishReason": "STOP", "content": {"parts": [{"text": json.dumps(reply)}]}}
        return httpx.Response(200, json={"candidates": [part]})

    llm = GeminiLLMAdapter(
        api_key="k",
        model="m",
        base_url="https://example.test",
        allow_external_upload=True,
        transport=httpx.MockTransport(_respond),
    )
    first, second, third = asyncio.run(llm.classify_batch(["a", "b", "c"]))
    assert first is not None and second is None and third is None


@pytest.mark.parametrize("skip_cluster", [False, True])
def test_slow_llm_never_silences_the_qa_window(tmp_path: Path, sample_problem_bank, skip_cluster: bool) -> None:
    clock, harness = _harness(_settings(tmp_path), sample_problem_bank)
    harness.tutor_agent.llm = _CountingLLM(clock, delay=7, reply="Bạn nói đúng rồi, hoàn toàn chính xác!")
    problem = sample_problem_bank.problems[0]

    async def _run():
        for n, text in enumerate(("đáp án A đúng không", "đáp án B đúng không"), start=1):
            await harness.triage_engine.triage_comment(_comment(text, n), active_problem=problem)
        if skip_cluster:
            first = harness.triage_engine.get_all_clusters()[0]
            harness.triage_engine.update_cluster_status(first.cluster_id, "SKIPPED")
        harness.fsm.state = StreamState.COMMENT_QA_WINDOW
        start = clock.now_ms()
        assert await harness._run_qa_window(problem)
        return start

    try:
        start = asyncio.run(clock.run(_run()))
        blocks = [b for _, b in harness.stage_sink.record.pushed_blocks]
        assert len(blocks) == harness.clusters_answered == (1 if skip_cluster else 2)
        assert harness.choreographer.max_silence_ms <= 3000
        assert clock.now_ms() > start
    finally:
        _close(harness)


def test_confirmation_is_dropped_unless_verified_correct(tmp_path: Path, sample_problem_bank) -> None:
    clock, harness = _harness(_settings(tmp_path), sample_problem_bank)
    harness.tutor_agent.llm = _CountingLLM(reply="Bạn nói đúng rồi, hoàn toàn chính xác!")
    problem = sample_problem_bank.problems[0]

    async def _run():
        text = "Thầy ơi sao bước 3 lại loại nghiệm x = 1 vậy ạ?"
        await harness.triage_engine.triage_comment(_comment(text, 1), active_problem=problem)
        harness.fsm.state = StreamState.COMMENT_QA_WINDOW
        assert await harness._run_qa_window(problem)

    try:
        asyncio.run(clock.run(_run()))
        (block,) = [b for _, b in harness.stage_sink.record.pushed_blocks]
        assert "đúng rồi" not in block.display_text
        assert harness.tutor_agent.llm.batches == []  # the step rule decided it
    finally:
        _close(harness)


def test_ingestion_survives_chat_errors_and_observer_errors(tmp_path: Path, sample_problem_bank) -> None:
    clock, harness = _harness(_settings(tmp_path), sample_problem_bank)
    failures = [3]
    seen: list[str] = []

    class _Flaky(MockChatSimulator):
        async def fetch_new_comments(self, max_items=100):
            if failures[0]:
                failures[0] -= 1
                raise RuntimeError("chat down")
            return await super().fetch_new_comments(max_items=max_items)

    def _observe(raw, classification):
        seen.append(classification.intent)
        raise RuntimeError("observer bug")

    harness.chat_adapter = _Flaky(clock=clock, comments_per_minute=60, ratios=(1, 0, 0, 0), seed=1)
    harness.on_comment_triaged = _observe

    try:
        summary = asyncio.run(clock.run(harness.run()))
        assert failures[0] == 0 and summary.problems_completed == 1
        assert sum(s.total_votes for s in summary.poll_snapshots.values()) > 0
        assert len(seen) == summary.total_comments_ingested > 0
    finally:
        _close(harness)
