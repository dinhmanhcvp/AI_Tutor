"""LLM adapters for distillation Stages 3-4."""

from distillation.adapters.llm.base import BaseDistillLLMAdapter, LLMOutputError
from distillation.adapters.llm.mock_llm import MockLLMAdapter
from distillation.adapters.llm.structured_llm import ExternalUsage, GeminiClient, GeminiLLMAdapter, ProviderError
from distillation.config import DistillationSettings


def build_llm_adapter(provider: str, settings: DistillationSettings | None = None) -> BaseDistillLLMAdapter:
    """Offline mock, or Gemini configured by ``settings``."""
    if provider == "gemini" and settings is not None:
        return GeminiLLMAdapter(
            GeminiClient(
                api_key=settings.llm_api_key,
                model=settings.llm_model,
                base_url=settings.gemini_base_url,
                allow_external_upload=settings.allow_external_upload,
            ),
            cache_dir=settings.workspace_dir / "llm_cache",
        )
    if provider != "mock":
        raise NotImplementedError(f"llm_provider={provider!r} chưa có (Phase 4 chỉ có 'mock' hoặc 'gemini').")
    from distillation.adapters.llm import mock_align, mock_extract

    return MockLLMAdapter({**mock_align.HANDLERS, **mock_extract.HANDLERS})


__all__ = [
    "BaseDistillLLMAdapter",
    "ExternalUsage",
    "GeminiClient",
    "GeminiLLMAdapter",
    "LLMOutputError",
    "MockLLMAdapter",
    "ProviderError",
    "build_llm_adapter",
]
