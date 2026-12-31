"""Abstract Vision OCR adapter interface for board LaTeX extraction."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from distillation.schemas.raw import OCRResult


class BaseOCRAdapter(ABC):
    """Abstract interface converting a stable board keyframe image into structured LaTeX."""

    @abstractmethod
    def extract_board(self, image_path: Path) -> OCRResult:
        """Analyze a masked board keyframe image and return structured LaTeX lines."""


OCRAdapter = BaseOCRAdapter
