"""LLM adapters for distillation Stages 3-4."""

from distillation.adapters.llm.base import BaseDistillLLMAdapter, LLMOutputError
from distillation.adapters.llm.mock_llm import MockLLMAdapter



def build_llm_adapter(provider: str) -> BaseDistillLLMAdapter:
    """Adapter for ``provider``; only the offline mock exists until Phase 4."""
    if provider != "mock":
        raise NotImplementedError(f"llm_provider={provider!r} chưa có (Phase 4); hãy dùng 'mock'.")
    from distillation.adapters.llm import mock_align, mock_extract

    return MockLLMAdapter({**mock_align.HANDLERS, **mock_extract.HANDLERS})


__all__ = ["BaseDistillLLMAdapter", "LLMOutputError", "MockLLMAdapter", "build_llm_adapter"]
