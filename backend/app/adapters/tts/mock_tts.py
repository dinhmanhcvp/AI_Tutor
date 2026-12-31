"""Offline mock TTS adapter: deterministic duration, injectable latency, failures and hangs."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Optional

from app.adapters.tts.base import BaseTTSAdapter, TTSResult
from app.core.clock import Clock
from app.tools.math_tts_normalizer import VietnameseMathTTSNormalizer

MS_PER_WORD = 330
MIN_DURATION_MS = 900
HANG_SECONDS = 3600.0


class MockTTSError(RuntimeError):
    """Simulated provider failure (HTTP 5xx, quota, network)."""


@dataclass(frozen=True)
class MockTTSCall:
    block_id: str
    spoken_text: str
    started_ms: int
    finished_ms: Optional[int]
    outcome: str  # "ok" | "error" | "hang"


class MockTTSAdapter(BaseTTSAdapter):
    """Zero-cost TTS simulation. Duration is ~330 ms per spoken word."""

    provider_name = "mock"

    def __init__(
        self,
        clock: Clock,
        latency_sec: float = 0.12,
        fail_block_ids: Optional[set[str]] = None,
        hang_block_ids: Optional[set[str]] = None,
        failure_rate: float = 0.0,
        seed: int = 7,
        normalizer: Optional[VietnameseMathTTSNormalizer] = None,
    ) -> None:
        super().__init__(normalizer=normalizer)
        if not 0.0 <= failure_rate <= 1.0:
            raise ValueError("failure_rate must be within [0, 1]")
        self.clock = clock
        self.latency_sec = latency_sec
        self.fail_block_ids = set(fail_block_ids or ())
        self.hang_block_ids = set(hang_block_ids or ())
        self.failure_rate = failure_rate
        self._rng = random.Random(seed)
        self.calls: list[MockTTSCall] = []
        self.fail_all = False

    async def _synthesize_normalized(self, block_id: str, spoken_text: str) -> TTSResult:
        started = self.clock.now_ms()
        if block_id in self.hang_block_ids:
            self.calls.append(MockTTSCall(block_id, spoken_text, started, None, "hang"))
            await self.clock.sleep(HANG_SECONDS)
        await self.clock.sleep(self.latency_sec)
        roll = self._rng.random()
        if self.fail_all or block_id in self.fail_block_ids or roll < self.failure_rate:
            self.calls.append(MockTTSCall(block_id, spoken_text, started, self.clock.now_ms(), "error"))
            raise MockTTSError(f"mock TTS failure for {block_id}")
        words = max(1, len(spoken_text.split()))
        duration = max(MIN_DURATION_MS, words * MS_PER_WORD)
        finished = self.clock.now_ms()
        self.calls.append(MockTTSCall(block_id, spoken_text, started, finished, "ok"))
        return TTSResult(
            block_id=block_id,
            tts_text=spoken_text,
            audio_url=f"/media/tts/{block_id}.mp3",
            duration_ms=duration,
            provider=self.provider_name,
            latency_ms=float(finished - started),
        )
