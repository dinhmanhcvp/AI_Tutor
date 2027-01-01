"""VieNeu-TTS on this machine: one worker process for the whole server, one cached WAV per sentence.

`VieneuEngine` owns the process and the files, and outlives sessions. `VieneuTTSAdapter` is per session.
A caller that gives up does not stop the sentence being read: it still lands in the cache.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import itertools
import json
import logging
import os
import queue
import re
import subprocess
import threading
import time
import wave
from collections.abc import Awaitable, Callable, Sequence
from concurrent.futures import Future
from pathlib import Path
from typing import Any, Optional

from app.adapters.tts.base import BaseTTSAdapter, TTSResult, prepare_tts_text
from app.adapters.tts.edge_tts_adapter import _write_atomic

logger = logging.getLogger(__name__)

WORKER_SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "vieneu_worker.py"
RATE = 48_000
SENTENCE_GAP_MS = 250
MAX_CACHE_BYTES = 1 << 30  # about 3 hours of speech
MAX_DEATHS = 3  # in a row; the next START may try again
MIN_SENTENCE_CHARS = 12  # the model babbles on fragments such as "Bước 1."
AIR, AHEAD = 0, 1  # priorities: a block about to air, speech read ahead


class VieneuError(RuntimeError):
    """The message is safe to show to the operator."""


class _WorkerDied(Exception):
    pass


def split_sentences(text: str) -> list[str]:
    """Joining the result with spaces gives `text` back. Breaks only at whitespace, so 3.5 stays whole."""
    sentences: list[str] = []
    for part in re.split(r"(?<=[.!?…])\s+", text.strip()):
        if sentences and min(len(sentences[-1]), len(part)) < MIN_SENTENCE_CHARS:
            sentences[-1] += " " + part
        else:
            sentences.append(part)
    return sentences


class _Job:
    def __init__(self, text: Optional[str]) -> None:
        self.text = text  # None: only load the model
        self.future: Future[None] = Future()
        self.future.set_running_or_notify_cancel()  # a caller can leave, never cancel it
        self.waiters = 0


class VieneuEngine:
    def __init__(
        self,
        command: Sequence[str],
        cache_dir: Path,
        voice_id: str,
        *,
        load_timeout_sec: float = 180.0,
        sentence_timeout_sec: float = 20.0,
        max_cache_bytes: int = MAX_CACHE_BYTES,
    ) -> None:
        self.command = list(command)
        self.cache_dir = Path(cache_dir)
        self.voice_id = voice_id
        self.load_timeout_sec = load_timeout_sec
        self.sentence_timeout_sec = sentence_timeout_sec
        self.max_cache_bytes = max_cache_bytes
        self.version = ""
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._deaths = 0
        self._fatal = ""
        self._ids = itertools.count(1)
        self._queue: queue.PriorityQueue[tuple[int, int, Optional[_Job]]] = queue.PriorityQueue()
        self._jobs: dict[str, _Job] = {}
        self._jobs_lock = threading.Lock()  # held briefly, also on the event loop
        self._files_lock = threading.Lock()  # held during file work, never on the event loop
        self._in_use: set[Path] = set()  # files of the current session are never pruned
        self._closed = False
        self._thread = threading.Thread(target=self._run, name="vieneu-engine", daemon=True)
        self._thread.start()

    # ------------------------------------------------------------------ for the event loop
    def begin_session(self) -> None:
        """Forget the last session's files and crashes, and load the model in the background."""
        self._deaths, self._fatal = 0, ""
        with self._files_lock:
            self._in_use.clear()
        self._submit("", None, AIR)  # its waiter is never released, so it is never dropped

    async def load(self) -> None:
        await self._wait("", None, AIR)

    async def speak(self, sentence: str, priority: int) -> None:
        """Returns once the sentence is in the cache."""
        await self._wait(sentence, sentence, priority)

    async def _wait(self, key: str, text: Optional[str], priority: int) -> None:
        job = self._submit(key, text, priority)
        try:
            await asyncio.shield(asyncio.wrap_future(job.future))
        finally:
            job.waiters -= 1

    def _submit(self, key: str, text: Optional[str], priority: int) -> _Job:
        with self._jobs_lock:
            if self._closed:
                raise VieneuError("Giọng đọc đã tắt.")
            job = self._jobs.get(key)
            if job is None:
                job = self._jobs[key] = _Job(text)
            job.waiters += 1
            # Queued again on purpose: the earliest, most urgent entry wins and the others find it done.
            self._queue.put((priority, next(self._ids), job))
            return job

    # ------------------------------------------------------------------ files
    def _sentence_path(self, sentence: str) -> Path:
        name = hashlib.sha256(f"{self.version}\0{self.voice_id}\0{sentence}".encode("utf-8")).hexdigest()
        return self.cache_dir / f"s_{name}.wav"

    def missing(self, sentences: Sequence[str]) -> list[str]:
        """The sentences still to be read; the others are kept for this session."""
        with self._files_lock:
            return [s for s in dict.fromkeys(sentences) if not self._keep(self._sentence_path(s))]

    def _keep(self, path: Path) -> bool:
        try:
            os.utime(path)
        except FileNotFoundError:
            return False
        self._in_use.add(path)
        return True

    def join(self, sentences: Sequence[str]) -> tuple[str, int]:
        """One WAV for the block: (file name, duration in ms)."""
        parts = [self._sentence_path(s) for s in sentences]
        name = hashlib.sha256("".join(p.name for p in parts).encode()).hexdigest()
        path = self.cache_dir / f"b_{name}.wav"
        with self._files_lock:
            if not self._keep(path):
                buffer = io.BytesIO()
                with wave.open(buffer, "wb") as out:
                    out.setparams((1, 2, RATE, 0, "NONE", ""))
                    for i, part in enumerate(parts):
                        if i:
                            out.writeframes(bytes(2 * (RATE * SENTENCE_GAP_MS // 1000)))
                        with wave.open(str(part), "rb") as wav:
                            out.writeframes(wav.readframes(wav.getnframes()))
                _write_atomic(path, buffer.getvalue())
                self._in_use.add(path)
                self._prune()
            with wave.open(str(path), "rb") as wav:
                return path.name, -(-wav.getnframes() * 1000 // RATE)

    def _prune(self) -> None:
        """Oldest first. A session that alone exceeds the limit keeps its files."""
        entries = [(e.stat(), Path(e.path)) for e in os.scandir(self.cache_dir) if e.name.endswith(".wav")]
        total = sum(stat.st_size for stat, _ in entries)
        for stat, path in sorted(entries, key=lambda item: item[0].st_mtime):
            if total <= self.max_cache_bytes:
                return
            if path in self._in_use:
                continue
            try:
                path.unlink()
                total -= stat.st_size
            except OSError:  # Windows: still being sent to a browser
                logger.debug("cache file busy: %s", path.name)

    # ------------------------------------------------------------------ worker thread
    def _run(self) -> None:
        while True:
            _, _, job = self._queue.get()
            if job is None:
                break
            with self._jobs_lock:
                if job.future.done():
                    continue
                if job.waiters <= 0:  # nobody waits and it has not started
                    self._forget(job)
                    continue
            try:
                self._work(job)
                error = None
            except VieneuError as exc:
                error = exc
            except Exception as exc:
                logger.exception("vieneu sentence failed")
                error = VieneuError(f"Không ghi được tệp giọng đọc ({type(exc).__name__}).")
            with self._jobs_lock:
                self._forget(job)
                if error is None:
                    job.future.set_result(None)
                else:
                    job.future.set_exception(error)
        self._stop_process()
        with self._jobs_lock:
            for job in self._jobs.values():
                job.future.set_exception(VieneuError("Giọng đọc đã tắt."))
            self._jobs.clear()

    def _forget(self, job: _Job) -> None:
        key = job.text or ""
        if self._jobs.get(key) is job:
            del self._jobs[key]

    def _work(self, job: _Job) -> None:
        for _ in range(2):
            if self._closed or self._deaths >= MAX_DEATHS:
                break
            try:
                self._ensure_process()
                if job.text is not None and self.missing([job.text]):
                    self._read_aloud(job.text)
                    self._deaths = 0
                return
            except _WorkerDied:
                logger.warning("vieneu worker stopped or hung")
                self._deaths += 1
                self._stop_process()
        raise VieneuError(self._fatal or "Giọng đọc VieNeu-TTS dừng đột ngột nhiều lần.")

    def _read_aloud(self, sentence: str) -> None:
        final = self._sentence_path(sentence)
        part = final.with_suffix(".part")
        request_id = next(self._ids)
        reply = self._exchange(
            {"id": request_id, "text": sentence, "path": str(part)},
            lambda m: m.get("id") == request_id,
            self.sentence_timeout_sec + 0.3 * len(sentence),
        )
        if reply.get("ok") is not True:
            raise VieneuError(f"Giọng đọc không đọc được câu: {sentence[:80]}")
        try:
            with wave.open(str(part), "rb") as wav:
                if wav.getparams()[:3] != (1, 2, RATE) or not wav.getnframes():
                    raise wave.Error("unexpected format")
        except (wave.Error, EOFError):
            raise VieneuError("Giọng đọc trả về tệp âm thanh hỏng.") from None
        with self._files_lock:
            os.replace(part, final)
            self._in_use.add(final)

    def _ensure_process(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        self._stop_process()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        # Next to the public media folder, not inside it: the log can quote what is being read.
        with open(self.cache_dir.parent.parent / "vieneu_worker.log", "wb") as log:
            self._proc = subprocess.Popen(
                self.command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=log,
                env={**os.environ, "HF_HUB_OFFLINE": "1", "PYTHONUTF8": "1"},
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        reply = self._exchange(None, lambda m: "ready" in m or "fatal" in m, self.load_timeout_sec)
        if "fatal" in reply:
            self._deaths = MAX_DEATHS  # starting it again changes nothing
            self._stop_process()
            self._fatal = f"Chưa dùng được giọng VieNeu-TTS: {reply['fatal']}."[:200]
            raise VieneuError(self._fatal)
        self.version = str(reply.get("version", ""))

    def _exchange(
        self, request: Optional[dict[str, Any]], wanted: Callable[[dict[str, Any]], bool], timeout_sec: float
    ) -> dict[str, Any]:
        """Send and wait for the matching reply; any other line is ignored."""
        proc = self._proc
        assert proc is not None and proc.stdin is not None and proc.stdout is not None
        if self._closed:
            raise _WorkerDied
        timer = threading.Timer(timeout_sec, proc.kill)  # makes readline() return
        timer.daemon = True
        timer.start()
        try:
            if request is not None:
                proc.stdin.write(json.dumps(request, ensure_ascii=False).encode("utf-8") + b"\n")
                proc.stdin.flush()
            while line := proc.stdout.readline(1 << 16):
                try:
                    message = json.loads(line)
                except ValueError:
                    continue
                if isinstance(message, dict) and wanted(message):
                    return message
        except OSError:
            pass
        finally:
            timer.cancel()
        raise _WorkerDied

    def _stop_process(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        proc.kill()
        for pipe in (proc.stdin, proc.stdout):
            try:
                pipe.close()  # type: ignore[union-attr]
            except OSError:
                pass
        proc.wait()

    def close(self) -> None:
        """Blocks until the process is gone."""
        with self._jobs_lock:
            self._closed = True
        proc = self._proc
        if proc is not None:
            proc.kill()
        self._queue.put((-1, 0, None))
        self._thread.join(timeout=10)


_engines: dict[tuple[Any, ...], VieneuEngine] = {}


def shared_engine(python: Path, voice: str, precision: str, media_dir: Path) -> VieneuEngine:
    """The server's single engine for these settings."""
    if not python.is_file():
        raise VieneuError("Chưa dùng được giọng VieNeu-TTS: không thấy môi trường, kiểm tra VIENEU_PYTHON trong .env.")
    key = (python, voice, precision, media_dir)
    if key not in _engines:
        command = [str(python), str(WORKER_SCRIPT), voice, precision]
        _engines[key] = VieneuEngine(command, media_dir / "vieneu", f"{voice}\0{precision}")
    return _engines[key]


def close_engines() -> None:
    while _engines:
        _engines.popitem()[1].close()


class VieneuTTSAdapter(BaseTTSAdapter):
    provider_name = "vieneu"

    def __init__(self, engine: VieneuEngine) -> None:
        super().__init__()
        self.engine = engine
        engine.begin_session()

    def sentences(self, text: str) -> list[str]:
        return split_sentences(prepare_tts_text(text, self._normalizer))

    async def prewarm(
        self, sentences: Sequence[str], on_progress: Optional[Callable[[int, int], Awaitable[None]]] = None
    ) -> None:
        """Read `sentences` into the cache, behind anything that is about to air."""
        await self.engine.load()
        wanted = list(dict.fromkeys(sentences))
        missing = await asyncio.to_thread(self.engine.missing, wanted)
        done = len(wanted) - len(missing)
        if on_progress:
            await on_progress(done, len(wanted))
        for sentence in missing:
            await self.engine.speak(sentence, AHEAD)
            done += 1
            if on_progress:
                await on_progress(done, len(wanted))

    async def _synthesize_normalized(self, block_id: str, spoken_text: str) -> TTSResult:
        started = time.perf_counter()
        if not self.engine.version:
            await self.engine.load()
        sentences = split_sentences(spoken_text)
        missing = await asyncio.to_thread(self.engine.missing, sentences)
        await asyncio.gather(*(self.engine.speak(s, AIR) for s in missing))
        name, duration_ms = await asyncio.to_thread(self.engine.join, sentences)
        return TTSResult(
            block_id=block_id,
            tts_text=spoken_text,
            audio_url=f"/media/tts/vieneu/{name}",
            duration_ms=duration_ms,
            provider=self.provider_name,
            latency_ms=round((time.perf_counter() - started) * 1000, 3),
        )
