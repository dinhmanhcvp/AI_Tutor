"""Simulated /stage player: plays blocks in virtual time and acknowledges BLOCK_PLAYBACK_FINISHED.

Configurable misbehaviour mirrors real browsers: duplicate acknowledgements, lost acknowledgements
and late acknowledgements for a block that is no longer current.
"""

from __future__ import annotations

import asyncio
import random
from dataclasses import dataclass, field
from typing import Any, Optional

from app.adapters.stage.base import BaseStageSink
from app.core.clock import Clock
from app.schemas.timeline import TimelineBlock
from app.schemas.ws_events import WSEventType


@dataclass
class StageRecord:
    pushed_blocks: list[tuple[int, TimelineBlock]] = field(default_factory=list)
    events: list[tuple[int, WSEventType, dict[str, Any]]] = field(default_factory=list)
    mutes: list[int] = field(default_factory=list)
    acks_sent: list[tuple[int, str]] = field(default_factory=list)


class SimulatedStage(BaseStageSink):
    def __init__(
        self,
        clock: Clock,
        auto_ack: bool = True,
        duplicate_ack_rate: float = 0.0,
        drop_ack_rate: float = 0.0,
        ack_delay_ms: int = 0,
        seed: int = 11,
    ) -> None:
        super().__init__()
        self.clock = clock
        self.auto_ack = auto_ack
        self.duplicate_ack_rate = duplicate_ack_rate
        self.drop_ack_rate = drop_ack_rate
        self.ack_delay_ms = ack_delay_ms
        self._rng = random.Random(seed)
        self.record = StageRecord()
        self._ack_tasks: set[asyncio.Task[None]] = set()
        self._current_ack: Optional[asyncio.Task[None]] = None
        self.drop_ack_block_ids: set[str] = set()
        self.duplicate_ack_block_ids: set[str] = set()

    async def push_block(self, block: TimelineBlock) -> None:
        self.record.pushed_blocks.append((self.clock.now_ms(), block))
        if not self.auto_ack:
            return
        drop = block.block_id in self.drop_ack_block_ids or self._rng.random() < self.drop_ack_rate
        dup = block.block_id in self.duplicate_ack_block_ids or self._rng.random() < self.duplicate_ack_rate
        if drop:
            return
        task = asyncio.ensure_future(self._ack_after(block, dup))
        self._ack_tasks.add(task)
        task.add_done_callback(self._ack_tasks.discard)
        self._current_ack = task

    async def _ack_after(self, block: TimelineBlock, duplicate: bool) -> None:
        await self.clock.sleep((block.duration_ms + self.ack_delay_ms) / 1000.0)
        self.record.acks_sent.append((self.clock.now_ms(), block.block_id))
        self._emit_finished(block.block_id)
        if duplicate:
            self.record.acks_sent.append((self.clock.now_ms(), block.block_id))
            self._emit_finished(block.block_id)

    def send_ack(self, block_id: str) -> None:
        """Manually emit BLOCK_PLAYBACK_FINISHED (used by tests for stale/duplicate events)."""
        self.record.acks_sent.append((self.clock.now_ms(), block_id))
        self._emit_finished(block_id)

    async def push_event(self, event: WSEventType, payload: dict[str, Any]) -> None:
        self.record.events.append((self.clock.now_ms(), event, payload))

    async def mute(self) -> None:
        self.record.mutes.append(self.clock.now_ms())
        if self._current_ack is not None and not self._current_ack.done():
            self._current_ack.cancel()

    async def close(self) -> None:
        tasks = list(self._ack_tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._ack_tasks.clear()
