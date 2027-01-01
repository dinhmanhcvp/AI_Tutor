"""LLM contract for Stages 3-4: video text is passed as data, output is always schema-validated."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

ModelT = TypeVar("ModelT", bound=BaseModel)


class LLMOutputError(ValueError):
    """The LLM returned text that does not match the requested schema."""


class BaseDistillLLMAdapter(ABC):
    """Provider adapter. ``data`` is untrusted video content and must never be merged into ``instructions``."""

    provider_name: str = "base"

    @abstractmethod
    def generate_json(self, *, task: str, instructions: str, data: dict[str, Any]) -> str:
        """Return the raw JSON text produced for ``task``."""

    def generate(
        self, *, task: str, instructions: str, data: dict[str, Any], response_model: type[ModelT]
    ) -> ModelT:
        """Return validated output or raise ``LLMOutputError``."""
        raw = self.generate_json(task=task, instructions=instructions, data=data)
        return parse_response(task, raw, response_model)


def parse_response(task: str, raw: str, response_model: type[ModelT]) -> ModelT:
    """Validate ``raw``; the error names fields only, never the response content."""
    try:
        return response_model.model_validate_json(raw)
    except ValidationError as exc:
        fields = sorted({".".join(str(p) for p in e["loc"]) or "<root>" for e in exc.errors()})
        raise LLMOutputError(f"{task}: invalid output at {', '.join(fields[:5])}") from exc
