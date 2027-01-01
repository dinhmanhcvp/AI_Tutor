"""Deterministic offline LLM: one handler per task, no network."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from typing import Any

from distillation.adapters.llm.base import BaseDistillLLMAdapter

MockHandler = Callable[[dict[str, Any]], Any]


class MockLLMAdapter(BaseDistillLLMAdapter):
    """Dispatch to ``handlers[task]``. A handler returns JSON-serializable data, or a str used verbatim."""

    provider_name = "mock"

    def __init__(self, handlers: Mapping[str, MockHandler]) -> None:
        self._handlers = dict(handlers)
        self.calls: list[dict[str, Any]] = []

    def generate_json(self, *, task: str, instructions: str, data: dict[str, Any]) -> str:
        self.calls.append({"task": task, "instructions": instructions, "data": data})
        if task not in self._handlers:
            raise KeyError(f"MockLLMAdapter has no handler for task {task!r}.")
        result = self._handlers[task](data)
        return result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
