"""Edge-TTS adapter: content-addressed mp3 cache, atomic writes, duration taken from the stream."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Optional

from app.adapters.tts.base import BaseTTSAdapter, TTSResult
from app.tools.math_tts_normalizer import VietnameseMathTTSNormalizer

_BYTES_PER_MS = 6  # edge-tts always returns 48 kbit/s constant-bitrate mp3


class EdgeTTSError(RuntimeError):
    pass


def _edge_communicate(text: str, voice: str) -> Any:
    import edge_tts

    return edge_tts.Communicate(text, voice)


def _write_atomic(path: Path, data: bytes) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


class EdgeTTSAdapter(BaseTTSAdapter):
    provider_name = "edge_tts"

    def __init__(
        self,
        media_dir: Path,
        voice: str,
        timeout_sec: float = 10.0,
        communicate_factory: Callable[[str, str], Any] = _edge_communicate,
        normalizer: Optional[VietnameseMathTTSNormalizer] = None,
    ) -> None:
        super().__init__(normalizer=normalizer)
        self.media_dir = Path(media_dir)
        self.voice = voice
        self.timeout_sec = timeout_sec
        self._communicate_factory = communicate_factory

    async def _synthesize_normalized(self, block_id: str, spoken_text: str) -> TTSResult:
        started = time.perf_counter()
        name = hashlib.sha256(f"{self.voice}\0{spoken_text}".encode("utf-8")).hexdigest()
        audio_path = self.media_dir / f"{name}.mp3"
        meta_path = self.media_dir / f"{name}.json"  # written last: marks a complete entry
        duration_ms = self._cached_duration(audio_path, meta_path)
        if duration_ms is None:
            try:
                audio, duration_ms = await asyncio.wait_for(self._collect(spoken_text), self.timeout_sec)
                self.media_dir.mkdir(parents=True, exist_ok=True)
                _write_atomic(audio_path, audio)
                _write_atomic(meta_path, json.dumps({"duration_ms": duration_ms}).encode("utf-8"))
            except (asyncio.CancelledError, EdgeTTSError):
                raise
            except Exception as exc:
                raise EdgeTTSError(f"edge-tts thất bại ({type(exc).__name__}).") from exc
        return TTSResult(
            block_id=block_id,
            tts_text=spoken_text,
            audio_url=f"/media/tts/{name}.mp3",
            duration_ms=duration_ms,
            provider=self.provider_name,
            latency_ms=round((time.perf_counter() - started) * 1000, 3),
        )

    @staticmethod
    def _cached_duration(audio_path: Path, meta_path: Path) -> Optional[int]:
        try:
            duration = json.loads(meta_path.read_text(encoding="utf-8"))["duration_ms"]
            if isinstance(duration, int) and duration > 0 and audio_path.stat().st_size > 0:
                return duration
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return None

    async def _collect(self, text: str) -> tuple[bytes, int]:
        audio = bytearray()
        end_ticks = 0  # 100 ns units
        async for chunk in self._communicate_factory(text, self.voice).stream():
            if chunk["type"] == "audio":
                audio += chunk["data"]
            elif chunk["type"] in ("WordBoundary", "SentenceBoundary"):
                end_ticks = max(end_ticks, int(chunk["offset"] + chunk["duration"]))
        if not audio or end_ticks <= 0:
            raise EdgeTTSError("edge-tts trả về luồng rỗng hoặc không có mốc thời gian.")
        # Boundaries stop at the last word; the byte count also covers the trailing silence.
        return bytes(audio), max(end_ticks // 10_000, len(audio) // _BYTES_PER_MS)
