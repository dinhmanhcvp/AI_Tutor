"""Abstract TTS adapter with the single mandatory normalization point (CONTEXT.md rule 3).

`BaseTTSAdapter.synthesize()` is the only public entry point. It runs every text through
`VietnameseMathTTSNormalizer` and refuses to forward anything still containing raw LaTeX tokens,
then delegates to the provider-specific `_synthesize_normalized()`. Concrete adapters cannot
receive un-normalized text.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.timeline import FORBIDDEN_TTS_CHARS
from app.tools.math_tts_normalizer import VietnameseMathTTSNormalizer


class TTSNormalizationError(ValueError):
    """Raised when normalized text would still leak raw LaTeX into speech."""


class TTSResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    block_id: str = Field(min_length=1)
    tts_text: str = Field(min_length=1)
    audio_url: str = Field(min_length=1)
    duration_ms: int = Field(gt=0)
    provider: str
    latency_ms: float = Field(default=0.0, ge=0.0)


_shared_normalizer: Optional[VietnameseMathTTSNormalizer] = None


def prepare_tts_text(text: str, normalizer: Optional[VietnameseMathTTSNormalizer] = None) -> str:
    """Normalize LaTeX/math to spoken Vietnamese and assert zero forbidden characters."""
    global _shared_normalizer
    if normalizer is None:
        if _shared_normalizer is None:
            _shared_normalizer = VietnameseMathTTSNormalizer()
        normalizer = _shared_normalizer
    spoken = " ".join(normalizer.normalize(text).split())
    leaked = [ch for ch in FORBIDDEN_TTS_CHARS if ch in spoken]
    if leaked:
        raise TTSNormalizationError(f"raw LaTeX tokens {leaked} survived normalization: {spoken!r}")
    if not spoken:
        raise TTSNormalizationError(f"text normalized to empty speech: {text!r}")
    return spoken


class BaseTTSAdapter(ABC):
    """Contract for Edge-TTS, ElevenLabs (Phase 4) and the offline mock."""

    provider_name: str = "abstract"

    def __init__(self, normalizer: Optional[VietnameseMathTTSNormalizer] = None) -> None:
        self._normalizer = normalizer

    async def synthesize(self, block_id: str, text: str) -> TTSResult:
        """Normalize then synthesize. This is the only path by which text reaches a TTS provider."""
        spoken = prepare_tts_text(text, self._normalizer)
        result = await self._synthesize_normalized(block_id, spoken)
        if result.tts_text != spoken:
            raise TTSNormalizationError("adapter altered the normalized text it was given")
        return result

    @abstractmethod
    async def _synthesize_normalized(self, block_id: str, spoken_text: str) -> TTSResult:
        """Provider-specific synthesis of already-normalized Vietnamese speech."""
