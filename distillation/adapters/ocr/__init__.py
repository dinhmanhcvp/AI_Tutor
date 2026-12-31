"""Vision OCR adapter exports."""

from __future__ import annotations

from distillation.adapters.ocr.base import BaseOCRAdapter, OCRAdapter
from distillation.adapters.ocr.mock_ocr import MockOCRAdapter

__all__ = ["BaseOCRAdapter", "MockOCRAdapter", "OCRAdapter"]
