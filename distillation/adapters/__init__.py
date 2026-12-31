"""External model adapters (Vision OCR and Structured LLM) for Lecture Distillation."""

from __future__ import annotations

from distillation.adapters.ocr import BaseOCRAdapter, MockOCRAdapter, OCRAdapter

__all__ = ["BaseOCRAdapter", "MockOCRAdapter", "OCRAdapter"]
