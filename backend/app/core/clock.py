"""Injectable clocks for the live harness: a real asyncio clock and a deterministic virtual clock.

Every component that waits (FSM director, choreographer, chat simulator, stage simulator) takes a
`Clock` so that tests and `run_simulation.py` can run a whole livestream in virtual time without
any real sleeping.
"""

from __future__ import annotations

import asyncio
import heapq
import itertools
import math
import time
from abc import ABC, abstractmethod
from typing import Any, Awaitable, Callable, Coroutine, Optional, TypeVar

T = TypeVar("T")

# Upper bound of event-loop spins used to detect quiescence when the loop does not expose `_ready`.
_FALLBACK_SPINS = 64
_MAX_SPINS = 10_000


class VirtualClockDeadlock(RuntimeError):
    """Raised when the main coroutine waits forever: no timers, no runnable tasks, no thread work."""


def _consume_future_exception(fut: asyncio.Future[Any]) -> None:
    """Prevent 'Task exception was never retrieved' on cancelled/abandoned background futures."""
    if not fut.cancelled():
        fut.exception()


class Clock(ABC):
    """Time source plus sleeping primitive shared by every harness component."""

    @abstractmethod
    def now_ms(self) -> int:
        """Current time in milliseconds (monotonic)."""

    @abstractmethod
    async def sleep(self, seconds: float) -> None:
        """Suspend the calling task for `seconds`."""

    @abstractmethod
    async def run_blocking(self, fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        """Run a blocking callable (e.g. SymPy sandbox I/O) in a worker thread without blocking the loop."""

    async def wait_for(
        self,
        aw: Awaitable[T],
        timeout: float,
        cancel_on_timeout: bool = True,
    ) -> T:
        """Await `aw` for at most `timeout` seconds of this clock's time.

        Raises `asyncio.TimeoutError` on expiry. When `aw` is an existing future/task and
        `cancel_on_timeout` is False, the caller keeps ownership and decides what to do with it.
        """
        created = not isinstance(aw, asyncio.Future)
        task: asyncio.Future[T] = asyncio.ensure_future(aw)
        timer = asyncio.ensure_future(self.sleep(max(0.0, timeout)))
        try:
            done, _ = await asyncio.wait({task, timer}, return_when=asyncio.FIRST_COMPLETED)
        except asyncio.CancelledError:
            timer.cancel()
            timer.add_done_callback(_consume_future_exception)
            if created:
                task.cancel()
                task.add_done_callback(_consume_future_exception)
            raise
        if task in done:
            timer.cancel()
            timer.add_done_callback(_consume_future_exception)
            return task.result()
        if created or cancel_on_timeout:
            task.cancel()
            task.add_done_callback(_consume_future_exception)
        raise asyncio.TimeoutError(f"timed out after {timeout:.3f}s")


class RealClock(Clock):
    """Wall-clock implementation used in production."""

    def now_ms(self) -> int:
        return int(time.monotonic() * 1000)

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(max(0.0, seconds))

    async def run_blocking(self, fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        return await asyncio.to_thread(fn, *args, **kwargs)


class VirtualClock(Clock):
    """Discrete-event virtual clock for asyncio.

    `sleep()` registers a timer in a heap; the driver (`run()` or `advance()`) jumps virtual time
    to the next timer only once every other task is idle and no blocking thread work is pending.
    Thread work started through `run_blocking()` freezes virtual time until it completes, so
    results stay deterministic even though SymPy runs in a real subprocess.
    """

    def __init__(self, start_ms: int = 0) -> None:
        self._now_ms = start_ms
        self._timers: list[tuple[int, int, asyncio.Future[None]]] = []
        self._seq = itertools.count()
        self._blocking: set[asyncio.Future[Any]] = set()

    def now_ms(self) -> int:
        return self._now_ms

    async def sleep(self, seconds: float) -> None:
        if seconds <= 0:
            await asyncio.sleep(0)
            return
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[None] = loop.create_future()
        wake_ms = self._now_ms + max(1, math.ceil(seconds * 1000))
        heapq.heappush(self._timers, (wake_ms, next(self._seq), fut))
        await fut

    async def run_blocking(self, fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        fut: asyncio.Future[T] = asyncio.ensure_future(asyncio.to_thread(fn, *args, **kwargs))
        self._blocking.add(fut)
        fut.add_done_callback(lambda f: (self._blocking.discard(f), _consume_future_exception(f)))
        return await asyncio.shield(fut)

    def pending_timers(self) -> int:
        return sum(1 for _, _, fut in self._timers if not fut.done())

    async def _settle(self) -> None:
        """Yield until no other callback is runnable and no blocking thread work is pending."""
        loop = asyncio.get_running_loop()
        while True:
            ready = getattr(loop, "_ready", None)
            spins = _MAX_SPINS if ready is not None else _FALLBACK_SPINS
            for _ in range(spins):
                await asyncio.sleep(0)
                if ready is not None and not ready:
                    break
            if self._blocking:
                await asyncio.wait(set(self._blocking), return_when=asyncio.FIRST_COMPLETED)
                continue
            return

    def _pop_next_timer(self, limit_ms: Optional[int] = None) -> bool:
        """Fire the earliest live timer (optionally only if due before `limit_ms`)."""
        while self._timers:
            wake_ms, _, fut = self._timers[0]
            if fut.done():
                heapq.heappop(self._timers)
                continue
            if limit_ms is not None and wake_ms > limit_ms:
                return False
            heapq.heappop(self._timers)
            self._now_ms = max(self._now_ms, wake_ms)
            fut.set_result(None)
            return True
        return False

    async def advance(self, seconds: float) -> None:
        """Advance virtual time by `seconds`, firing every timer due in that window in order."""
        target = self._now_ms + max(0, math.ceil(seconds * 1000))
        while True:
            await self._settle()
            if not self._pop_next_timer(limit_ms=target):
                break
        self._now_ms = max(self._now_ms, target)
        await self._settle()

    async def run(self, main: Coroutine[Any, Any, T], max_virtual_sec: float = 24 * 3600) -> T:
        """Drive `main` to completion in virtual time."""
        deadline = self._now_ms + int(max_virtual_sec * 1000)
        task = asyncio.ensure_future(main)
        try:
            while not task.done():
                await self._settle()
                if task.done():
                    break
                if self._now_ms > deadline:
                    raise asyncio.TimeoutError(f"virtual run exceeded {max_virtual_sec}s")
                if not self._pop_next_timer():
                    if task.done():
                        break
                    raise VirtualClockDeadlock(
                        "main coroutine is waiting but no timer, runnable task or thread work exists"
                    )
        except BaseException:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            raise
        return task.result()
