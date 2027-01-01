"""LLM adapters for distillation Stages 3-4."""

from distillation.adapters.llm.base import BaseDistillLLMAdapter, LLMOutputError
from distillation.adapters.llm.mock_llm import MockLLMAdapter

__all__ = ["BaseDistillLLMAdapter", "LLMOutputError", "MockLLMAdapter"]
