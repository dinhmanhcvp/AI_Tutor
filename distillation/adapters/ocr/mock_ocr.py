"""Offline Mock Vision OCR adapter detecting progressive board lines without paid API calls."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from distillation.adapters.ocr.base import BaseOCRAdapter
from distillation.schemas.raw import OCRResult

_DEFAULT_PROGRESSIVE_LATEX_BANK: tuple[str, ...] = (
    r"\sqrt{2x - 1} = x - 2",
    r"x - 2 \ge 0 \Leftrightarrow x \ge 2",
    r"2x - 1 = (x - 2)^2 = x^2 - 4x + 4",
    r"x^2 - 6x + 5 = 0 \Leftrightarrow (x - 1)(x - 5) = 0",
    r"x = 5 \text{ (thỏa mãn)}, \quad x = 1 \text{ (loại)}",
)


def _estimate_text_line_bands(image_bgr: np.ndarray) -> int:
    """Count distinct horizontal ink bands in a masked board image for realistic mock OCR."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
    valid_mask = gray > 0
    valid_f = valid_mask.astype(np.float32)
    non_zero_rows = np.mean(valid_mask, axis=1) > 0.15

    gray_f = gray.astype(np.float32)
    weighted_bg = cv2.GaussianBlur(gray_f * valid_f, (21, 21), 4.0)
    weight = np.maximum(1e-6, cv2.GaussianBlur(valid_f, (21, 21), 4.0))
    local_bg = weighted_bg / weight
    ink = (np.abs(gray_f - local_bg) > 22.0) & valid_mask

    row_density = np.mean(ink, axis=1)
    active_rows = (row_density > 0.008) & non_zero_rows

    band_count = 0
    in_band = False
    current_span = 0
    gap_span = 0
    for is_active in active_rows:
        if bool(is_active):
            if not in_band:
                in_band = True
                current_span = 1
            else:
                current_span += 1
            gap_span = 0
        elif in_band:
            gap_span += 1
            if gap_span >= 4:
                if current_span >= 4:
                    band_count += 1
                in_band = False
                current_span = 0
    if in_band and current_span >= 4:
        band_count += 1

    return max(1, band_count)


class MockOCRAdapter(BaseOCRAdapter):
    """Deterministic offline Vision OCR adapter supporting scripted or band-estimated LaTeX."""

    def __init__(self, scripted_results: Optional[Sequence[OCRResult]] = None) -> None:
        self._scripted: Optional[list[OCRResult]] = (
            [res.model_copy(deep=True) for res in scripted_results]
            if scripted_results is not None
            else None
        )
        self.call_count: int = 0
        self.processed_images: list[Path] = []
        self._max_lines_emitted: int = 0

    def extract_board(self, image_path: Path) -> OCRResult:
        resolved = Path(image_path)
        if not resolved.is_file():
            raise FileNotFoundError(f"Keyframe image does not exist: {resolved}")

        image = cv2.imread(str(resolved), cv2.IMREAD_COLOR)
        if image is None or image.size == 0:
            raise ValueError(f"Could not decode keyframe image: {resolved}")

        idx = self.call_count
        self.call_count += 1
        self.processed_images.append(resolved)

        if self._scripted is not None and self._scripted:
            chosen = self._scripted[min(idx, len(self._scripted) - 1)]
            return chosen.model_copy(deep=True)

        detected_bands = _estimate_text_line_bands(image)
        line_count = max(detected_bands, min(self._max_lines_emitted + 1, len(_DEFAULT_PROGRESSIVE_LATEX_BANK)))
        self._max_lines_emitted = line_count

        lines: list[str] = []
        for line_idx in range(line_count):
            if line_idx < len(_DEFAULT_PROGRESSIVE_LATEX_BANK):
                lines.append(_DEFAULT_PROGRESSIVE_LATEX_BANK[line_idx])
            else:
                lines.append(rf"x_{{{line_idx + 1}}} = {line_idx + 1}")

        return OCRResult(
            board_latex_lines=lines,
            problem_statement=lines[0] if lines else None,
            has_diagram=False,
            annotations=[],
        )
