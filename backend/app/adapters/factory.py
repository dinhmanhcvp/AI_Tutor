"""Build the chat, LLM and TTS adapters named by the settings. No silent fallback to mocks."""

from __future__ import annotations

from typing import Optional

from app.adapters.chat.base import BaseChatAdapter
from app.adapters.llm.base import BaseLLMAdapter
from app.adapters.tts.base import BaseTTSAdapter
from app.config import PROJECT_ROOT, AppSettings
from app.core.clock import Clock, RealClock


def _unsupported(kind: str, name: str) -> NotImplementedError:
    return NotImplementedError(f"{kind}_PROVIDER={name!r} chưa được hỗ trợ.")


def create_chat_adapter(settings: AppSettings, clock: Optional[Clock] = None) -> BaseChatAdapter:
    clock = clock or RealClock()
    if settings.chat_provider == "mock":
        from app.adapters.chat.mock_sim import MockChatSimulator

        return MockChatSimulator(clock)
    if settings.chat_provider == "youtube":
        from app.adapters.chat.youtube import YouTubeChatAdapter

        return YouTubeChatAdapter(settings.youtube_api_key, settings.youtube_broadcast_id, clock=clock)
    raise _unsupported("CHAT", settings.chat_provider)


def create_llm_adapter(settings: AppSettings) -> BaseLLMAdapter:
    if settings.llm_provider == "mock":
        from app.adapters.llm.mock_llm import MockLLMAdapter

        return MockLLMAdapter()
    if settings.llm_provider == "gemini":
        from app.adapters.llm.gemini_llm import GeminiLLMAdapter

        return GeminiLLMAdapter(
            api_key=settings.gemini_api_key,
            model=settings.tutor_llm_model,
            base_url=settings.gemini_base_url,
            allow_external_upload=settings.allow_external_upload,
        )
    raise _unsupported("LLM", settings.llm_provider)


def create_tts_adapter(settings: AppSettings, clock: Optional[Clock] = None) -> BaseTTSAdapter:
    if settings.tts_provider == "mock":
        from app.adapters.tts.mock_tts import MockTTSAdapter

        return MockTTSAdapter(clock or RealClock())
    if settings.tts_provider == "edge_tts":
        # edge-tts also sends the text to Microsoft; it is our script, which may quote a viewer question.
        if not settings.allow_external_upload:
            raise RuntimeError("edge_tts gửi lời đọc tới Microsoft: cần ALLOW_EXTERNAL_UPLOAD=true.")
        from app.adapters.tts.edge_tts_adapter import EdgeTTSAdapter

        return EdgeTTSAdapter(settings.media_tts_dir, settings.edge_tts_voice)
    if settings.tts_provider == "vieneu":
        from app.adapters.tts.vieneu_adapter import VieneuTTSAdapter, shared_engine

        python = PROJECT_ROOT / settings.vieneu_python
        engine = shared_engine(python, settings.vieneu_voice, settings.vieneu_precision, settings.media_tts_dir)
        return VieneuTTSAdapter(engine)
    raise _unsupported("TTS", settings.tts_provider)
