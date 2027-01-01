"""Stage 2: 1-FPS streaming keyframe deduplication (ROI + SSIM + 1.5s stability) and Board OCR."""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict

from distillation.adapters.ocr import BaseOCRAdapter, MockOCRAdapter, OCRAdapter
from distillation.adapters.ocr.vision_llm_ocr import find_ocr_text_defect
from distillation.config import DistillationSettings
from distillation.schemas.raw import (
    BoundingBox,
    IngestArtifact,
    KeyframeStageOutput,
    KeyframeState,
    OCRResult,
    ROIConfig,
)
from distillation.stages.base import (
    BasePipelineStage,
    PipelineContext,
    StageExecutionResult,
    hash_stage_inputs,
)
from distillation.state_db import atomic_write_bytes, atomic_write_json

__all__ = [
    "BaseOCRAdapter",
    "DetectedKeyframe",
    "KeyframeOCRStage",
    "KeyframeStabilityDetector",
    "MockOCRAdapter",
    "OCRAdapter",
    "apply_roi_mask",
    "compute_newly_written_latex",
    "compute_ssim",
    "iter_sampled_video_frames",
]


def _normalize_latex_line(line: str) -> str:
    """Collapse internal whitespace for stable LaTeX line comparison."""
    return " ".join(line.strip().split())


def compute_newly_written_latex(
    previous_lines: Sequence[str],
    current_lines: Sequence[str],
    *,
    seen_counts: Optional[Counter[str]] = None,
) -> list[str]:
    """Compute ordered LaTeX lines newly written onto the board.

    When ``seen_counts`` (cumulative per-line max multiplicity across prior keyframes
    in the same lecture) is supplied, lines that scrolled off-screen and later
    scrolled back into view are not re-emitted as newly written, and ``seen_counts``
    is updated in place.
    """
    remaining_prev: Counter[str] = (
        Counter(seen_counts)
        if seen_counts is not None
        else Counter(_normalize_latex_line(line) for line in previous_lines if line.strip())
    )
    current_counts: Counter[str] = Counter()
    newly_written: list[str] = []
    for raw_line in current_lines:
        cleaned = raw_line.strip()
        if not cleaned:
            continue
        norm = _normalize_latex_line(cleaned)
        current_counts[norm] += 1
        if remaining_prev[norm] > 0:
            remaining_prev[norm] -= 1
        else:
            newly_written.append(cleaned)

    if seen_counts is not None:
        for norm, count in current_counts.items():
            if count > seen_counts[norm]:
                seen_counts[norm] = count

    return newly_written


def apply_roi_mask_with_validity(
    frame_bgr: np.ndarray,
    roi_config: Optional[ROIConfig] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Crop ``board_bbox`` and black out ``exclude_bboxes``, returning ``(masked_frame, valid_mask)``."""
    if frame_bgr is None or frame_bgr.size == 0:
        raise ValueError("Input frame_bgr must be a non-empty numpy array.")

    frame_h, frame_w = frame_bgr.shape[:2]
    cfg = roi_config or ROIConfig()

    if cfg.board_bbox is not None:
        clamped_board = cfg.board_bbox.clamp(frame_w, frame_h)
        if clamped_board is None:
            raise ValueError(
                f"board_bbox {cfg.board_bbox} does not intersect frame ({frame_w}x{frame_h})."
            )
    else:
        clamped_board = BoundingBox(x1=0, y1=0, x2=frame_w, y2=frame_h)

    bx1, by1, bx2, by2 = (
        clamped_board.x1,
        clamped_board.y1,
        clamped_board.x2,
        clamped_board.y2,
    )
    masked = frame_bgr[by1:by2, bx1:bx2].copy()
    roi_h, roi_w = masked.shape[:2]
    valid_mask = np.full((roi_h, roi_w), 255, dtype=np.uint8)

    for excl in cfg.exclude_bboxes:
        rx1 = max(0, excl.x1 - bx1)
        ry1 = max(0, excl.y1 - by1)
        rx2 = min(roi_w, excl.x2 - bx1)
        ry2 = min(roi_h, excl.y2 - by1)
        if rx2 > rx1 and ry2 > ry1:
            masked[ry1:ry2, rx1:rx2] = 0
            valid_mask[ry1:ry2, rx1:rx2] = 0

    if not np.any(valid_mask > 0):
        raise ValueError("exclude_bboxes masked out 100% of the board ROI.")

    return masked, valid_mask


def apply_roi_mask(
    frame_bgr: np.ndarray,
    roi_config: Optional[ROIConfig] = None,
) -> np.ndarray:
    """Crop ``board_bbox`` and zero out all ``exclude_bboxes`` (webcam, chat ticker)."""
    masked, _ = apply_roi_mask_with_validity(frame_bgr, roi_config)
    return masked


def _to_grayscale(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    raise ValueError(f"Unsupported image shape for grayscale conversion: {image.shape}")


@dataclass
class _CachedSSIMBase:
    """Precomputed first-argument SSIM statistics to avoid redundant 11x11 blurs."""

    img_f: np.ndarray
    ksize: tuple[int, int]
    mu1: np.ndarray
    mu1_sq: np.ndarray
    sigma1_sq: np.ndarray


def _prepare_ssim_base(gray: np.ndarray) -> _CachedSSIMBase:
    """Precompute ``(img_f, mu1, mu1_sq, sigma1_sq)`` once for a reference/anchor frame."""
    height, width = gray.shape
    win_h = min(11, height if height % 2 == 1 else max(1, height - 1))
    win_w = min(11, width if width % 2 == 1 else max(1, width - 1))
    ksize = (max(1, win_w), max(1, win_h))
    a_f = gray if gray.dtype == np.float32 else gray.astype(np.float32)
    mu1 = cv2.GaussianBlur(a_f, ksize, 1.5)
    mu1_sq = mu1 * mu1
    sigma1_sq = np.maximum(np.float32(0.0), cv2.GaussianBlur(a_f * a_f, ksize, 1.5) - mu1_sq)
    return _CachedSSIMBase(img_f=a_f, ksize=ksize, mu1=mu1, mu1_sq=mu1_sq, sigma1_sq=sigma1_sq)


def _compute_ssim_with_base(
    base_a: _CachedSSIMBase,
    gray_b: np.ndarray,
    *,
    valid_mask: Optional[np.ndarray] = None,
) -> float:
    """Compute SSIM against a precomputed ``_CachedSSIMBase`` using only 3 blurs instead of 5."""
    b_f = gray_b if gray_b.dtype == np.float32 else gray_b.astype(np.float32)
    ksize = base_a.ksize
    c1 = np.float32((0.01 * 255.0) ** 2)
    c2 = np.float32((0.03 * 255.0) ** 2)

    mu2 = cv2.GaussianBlur(b_f, ksize, 1.5)
    mu2_sq = mu2 * mu2
    mu1_mu2 = base_a.mu1 * mu2
    sigma2_sq = np.maximum(np.float32(0.0), cv2.GaussianBlur(b_f * b_f, ksize, 1.5) - mu2_sq)
    sigma12 = cv2.GaussianBlur(base_a.img_f * b_f, ksize, 1.5) - mu1_mu2

    numerator = (np.float32(2.0) * mu1_mu2 + c1) * (np.float32(2.0) * sigma12 + c2)
    denominator = (base_a.mu1_sq + mu2_sq + c1) * (base_a.sigma1_sq + sigma2_sq + c2)
    ssim_map = numerator / denominator

    if valid_mask is not None:
        mask_u8 = (
            valid_mask if valid_mask.dtype == np.uint8 else (valid_mask > 0).astype(np.uint8)
        )
        if cv2.countNonZero(mask_u8) > 0:
            mean_val = float(cv2.mean(ssim_map, mask=mask_u8)[0])
        else:
            mean_val = float(cv2.mean(ssim_map)[0])
    else:
        mean_val = float(cv2.mean(ssim_map)[0])

    return max(-1.0, min(1.0, mean_val))


def compute_ssim(
    image_a: np.ndarray,
    image_b: np.ndarray,
    *,
    valid_mask: Optional[np.ndarray] = None,
) -> float:
    """Compute Wang et al. Structural Similarity Index (SSIM) in float32 using OpenCV and NumPy."""
    gray_a = _to_grayscale(image_a)
    gray_b = _to_grayscale(image_b)
    if gray_a.shape != gray_b.shape:
        raise ValueError(f"SSIM requires matching shapes, got {gray_a.shape} vs {gray_b.shape}.")

    if np.array_equal(gray_a, gray_b):
        return 1.0

    base_a = _prepare_ssim_base(gray_a)
    return _compute_ssim_with_base(base_a, gray_b, valid_mask=valid_mask)


def _erode_valid_mask(valid_mask: np.ndarray) -> np.ndarray:
    """Shrink valid mask by 16px around exclusions to suppress DCT 16x16 macroblock bleed."""
    if np.all(valid_mask > 0):
        return valid_mask
    kernel = np.ones((9, 9), dtype=np.uint8)
    eroded = cv2.erode(valid_mask, kernel, iterations=2)
    return eroded if np.any(eroded > 0) else valid_mask


def _compute_local_background(
    gray: np.ndarray,
    valid_mask: np.ndarray,
    cached_weight: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Estimate smooth local board background via mask-normalized Gaussian blur."""
    valid_bool = valid_mask > 0
    valid_f = valid_bool.astype(np.float32)
    gray_f = gray.astype(np.float32)
    weighted_sum = cv2.GaussianBlur(gray_f * valid_f, (21, 21), 4.0)
    weight = (
        cached_weight
        if cached_weight is not None
        else np.maximum(np.float32(1e-6), cv2.GaussianBlur(valid_f, (21, 21), 4.0))
    )
    return weighted_sum / weight


def _extract_ink_mask(
    gray: np.ndarray,
    valid_mask: np.ndarray,
    cached_weight: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Return boolean mask of high-contrast ink/chalk strokes using mask-normalized blur."""
    if not np.any(valid_mask > 0):
        return np.zeros_like(gray, dtype=bool)
    local_bg = _compute_local_background(gray, valid_mask, cached_weight=cached_weight)
    return (np.abs(gray.astype(np.float32) - local_bg) > 22.0) & (valid_mask > 0)


def _compute_ink_density(
    gray: np.ndarray,
    valid_mask: np.ndarray,
    cached_weight: Optional[np.ndarray] = None,
) -> float:
    """Estimate fraction of valid board pixels containing high-contrast ink/chalk strokes."""
    valid_count = int(cv2.countNonZero(valid_mask))
    if valid_count == 0:
        return 0.0
    active = _extract_ink_mask(gray, valid_mask, cached_weight=cached_weight)
    return float(np.count_nonzero(active)) / float(valid_count)


def _compute_visual_delta_from_smooth(
    smooth_a: np.ndarray,
    smooth_b: np.ndarray,
    eroded_valid: np.ndarray,
    valid_count: int,
    *,
    codec_deadband: int = 5,
    base_a: Optional[_CachedSSIMBase] = None,
) -> tuple[float, float]:
    """Compute ``(delta_score, ssim_score)`` from pre-smoothed grayscale frames in float32."""
    if smooth_a is smooth_b:
        return 0.0, 1.0
    if valid_count <= 0:
        return 0.0, 1.0

    abs_diff = cv2.absdiff(smooth_a, smooth_b)
    above_deadband = cv2.subtract(abs_diff, codec_deadband)
    if cv2.countNonZero(above_deadband) == 0:
        return 0.0, 1.0

    denoised_b = np.where(abs_diff <= codec_deadband, smooth_a, smooth_b)
    if base_a is not None:
        ssim_score = _compute_ssim_with_base(base_a, denoised_b, valid_mask=eroded_valid)
    else:
        ssim_score = compute_ssim(smooth_a, denoised_b, valid_mask=eroded_valid)
    ssim_dissimilarity = max(0.0, 1.0 - ssim_score)

    changed_u8 = cv2.bitwise_and(cv2.subtract(abs_diff, 22), eroded_valid)
    changed_pixel_ratio = float(cv2.countNonZero(changed_u8)) / float(valid_count)

    delta_score = max(ssim_dissimilarity, changed_pixel_ratio)
    return delta_score, ssim_score


def _compute_visual_delta(
    gray_a: np.ndarray,
    gray_b: np.ndarray,
    eroded_valid: np.ndarray,
    *,
    codec_deadband: int = 5,
) -> tuple[float, float]:
    """Return ``(delta_score, ssim_score)`` suppressing sub-perceptual I/P-frame quantization drift."""
    if gray_a is gray_b or np.array_equal(gray_a, gray_b):
        return 0.0, 1.0
    valid_count = int(cv2.countNonZero(eroded_valid))
    if valid_count == 0:
        return 0.0, 1.0
    smooth_a = cv2.GaussianBlur(gray_a, (3, 3), 0.8)
    smooth_b = cv2.GaussianBlur(gray_b, (3, 3), 0.8)
    return _compute_visual_delta_from_smooth(
        smooth_a,
        smooth_b,
        eroded_valid,
        valid_count,
        codec_deadband=codec_deadband,
    )


def _compute_row_gradient_profile(gray: np.ndarray, eroded_valid: np.ndarray) -> np.ndarray:
    """Compute 1D per-row horizontal edge energy for fast vertical page-scroll alignment."""
    if gray.shape[1] < 2:
        return np.zeros(gray.shape[0], dtype=np.float32)
    valid_pair = (eroded_valid[:, 1:] > 0) & (eroded_valid[:, :-1] > 0)
    horiz_grad = np.abs(gray[:, 1:].astype(np.float32) - gray[:, :-1].astype(np.float32))
    masked_grad = np.where(valid_pair, horiz_grad, 0.0)
    row_counts = np.maximum(1, np.count_nonzero(valid_pair, axis=1))
    return np.sum(masked_grad, axis=1) / row_counts.astype(np.float32)


def _candidate_vertical_scroll_shifts(
    hist_profile: np.ndarray,
    curr_profile: np.ndarray,
    *,
    max_shift_ratio: float = 0.85,
    top_k: int = 6,
) -> list[int]:
    """Estimate top vertical scroll offsets ``dy`` where ``curr[y] ~= hist[y + dy]``."""
    height = int(hist_profile.shape[0])
    max_shift = int(height * max_shift_ratio)
    if height < 16 or max_shift < 2:
        return []

    if float(np.max(hist_profile)) < 1e-3 or float(np.max(curr_profile)) < 1e-3:
        return []

    # Non-negative edge profiles are 0 on blank background and spike only on text rows,
    # so direct correlation peaks strictly at text-line-to-text-line alignments.
    corr = np.correlate(hist_profile, curr_profile, mode="full")
    center = height - 1
    low = max(0, center - max_shift)
    high = min(corr.shape[0], center + max_shift + 1)
    window = corr[low:high]

    ranked_indices = np.argsort(window)[::-1]
    candidates: list[int] = []
    for rel_idx in ranked_indices:
        dy = int((low + int(rel_idx)) - center)
        if dy == 0:
            continue
        # Suppress neighbors within one text-line height (18px) to capture distinct line alignments
        if all(abs(dy - existing) > 18 for existing in candidates):
            candidates.append(dy)
            if len(candidates) >= top_k:
                break

    refined: list[int] = []
    for dy in candidates:
        # Search +-8px around each correlation peak so partially clipped text lines at
        # viewport/toolbar boundaries still snap to exact pixel-level alignment.
        for offset in (0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5, -6, 6, -7, 7, -8, 8):
            cand = dy + offset
            if cand != 0 and abs(cand) <= max_shift and cand not in refined:
                refined.append(cand)
    return refined


@dataclass
class DetectedKeyframe:
    """In-memory representation of a newly stabilized board keyframe ready for saving/OCR."""

    frame_index: int
    timestamp_sec: float
    change_score: float
    ssim_to_previous: float
    stability_duration_sec: float
    masked_bgr: np.ndarray


_MIN_SMALL_STROKE_PIXELS = 25


def _bbox_of_mask(mask: np.ndarray) -> Optional[tuple[int, int, int, int]]:
    """Return ``(x, y, w, h)`` bounding box of non-zero pixels in ``mask``, or None if empty."""
    mask_u8 = mask if mask.dtype == np.uint8 else mask.astype(np.uint8)
    x, y, w, h = cv2.boundingRect(mask_u8)
    if w <= 0 or h <= 0:
        return None
    return int(x), int(y), int(w), int(h)


def _is_mouse_cursor_artifact(
    *,
    curr_gray: np.ndarray,
    valid_mask: np.ndarray,
    cached_weight: Optional[np.ndarray],
    added_ink: np.ndarray,
    added_px: int,
    vanished_px: int,
    saw_transient_cursor: bool,
) -> bool:
    """Distinguish a moved/parked mouse or stylus cursor from a genuine written stroke."""
    bbox = _bbox_of_mask(added_ink)
    if bbox is None:
        return True
    bx, by, bw, bh = bbox

    # Tiny <= 6x6 stylus hover dot
    if bw <= 6 and bh <= 6 and added_px <= 25:
        return True

    # Compact cursor-sized bounding box checks
    if bw <= 30 and bh <= 36 and added_px <= 450:
        # 1) Rigid cursor sprite translated from old position in reference keyframe to new position
        if vanished_px >= 12 and 0.4 <= (added_px / float(vanished_px)) <= 2.5:
            return True

        # 2) Cursor glided across intermediate frames (leaving no ink trail) before parking
        if saw_transient_cursor and added_px <= 350:
            return True

        # 3) Two-tone OS pointer arrow (white interior + dark outline, or dark body + white halo)
        if bw <= 26 and bh <= 32 and added_px <= 280:
            local_bg = _compute_local_background(curr_gray, valid_mask, cached_weight=cached_weight)
            patch_diff = curr_gray[by : by + bh, bx : bx + bw].astype(np.float32) - local_bg[
                by : by + bh, bx : bx + bw
            ]
            darker_px = int(np.count_nonzero(patch_diff < -20.0))
            brighter_px = int(np.count_nonzero(patch_diff > 10.0))
            bright_fill_px = int(
                np.count_nonzero(
                    (curr_gray[by : by + bh, bx : bx + bw] >= 250)
                    & (local_bg[by : by + bh, bx : bx + bw] <= 242.0)
                )
            )
            if darker_px >= 8 and (brighter_px >= 6 or bright_fill_px >= 6):
                return True

    return False


class KeyframeStabilityDetector:
    """Streaming O(1)-memory keyframe detector enforcing board change, scroll dedup, and 1.5s stability."""

    def __init__(
        self,
        *,
        roi_config: Optional[ROIConfig] = None,
        stability_duration_sec: float = 1.5,
        change_threshold: float = 0.006,
        stability_threshold: float = 0.004,
        history_limit: int = 32,
    ) -> None:
        if stability_duration_sec <= 0.0:
            raise ValueError("stability_duration_sec must be > 0.")
        if stability_threshold > change_threshold:
            raise ValueError("stability_threshold must not exceed change_threshold.")
        if history_limit < 1:
            raise ValueError("history_limit must be >= 1.")

        self.roi_config = roi_config or ROIConfig()
        self.stability_duration_sec = stability_duration_sec
        self.change_threshold = change_threshold
        self.stability_threshold = stability_threshold

        self._reference_gray: Optional[np.ndarray] = None
        self._reference_smooth: Optional[np.ndarray] = None
        self._reference_ssim_base: Optional[_CachedSSIMBase] = None
        self._reference_ink: Optional[np.ndarray] = None
        self._committed_history: deque[tuple[np.ndarray, np.ndarray, np.ndarray]] = deque(
            maxlen=history_limit
        )
        self._prev_gray: Optional[np.ndarray] = None
        self._prev_smooth: Optional[np.ndarray] = None
        self._prev_ssim_base: Optional[_CachedSSIMBase] = None
        self._stable_anchor_gray: Optional[np.ndarray] = None
        self._stable_anchor_smooth: Optional[np.ndarray] = None
        self._stable_anchor_ssim_base: Optional[_CachedSSIMBase] = None
        self._small_anchor_smooth: Optional[np.ndarray] = None
        self._cached_frame_shape: Optional[tuple[int, int]] = None
        self._cached_board_slice: Optional[tuple[int, int, int, int]] = None
        self._cached_excl_slices: list[tuple[int, int, int, int]] = []
        self._cached_valid_mask: Optional[np.ndarray] = None
        self._eroded_valid: Optional[np.ndarray] = None
        self._eroded_bool: Optional[np.ndarray] = None
        self._eroded_valid_count: int = 0
        self._valid_blur_weight: Optional[np.ndarray] = None
        self._stable_start_sec: float = 0.0
        self._small_stable_start_sec: float = 0.0
        self._small_anchor_evaluated: bool = False
        self._saw_transient_cursor: bool = False

        # Pending stabilized state for small strokes (< change_threshold, > codec noise)
        self._pending_stable_candidate: Optional[DetectedKeyframe] = None
        self._pending_stable_gray: Optional[np.ndarray] = None
        self._pending_stable_smooth: Optional[np.ndarray] = None
        self._pending_stable_ink: Optional[np.ndarray] = None
        self._pending_valid_mask: Optional[np.ndarray] = None
        self.frames_observed: int = 0

    def _commit_state(
        self,
        gray: np.ndarray,
        smooth: np.ndarray,
        valid_mask: np.ndarray,
        eroded_valid: np.ndarray,
        ink_mask: Optional[np.ndarray] = None,
    ) -> None:
        """Record a committed keyframe into reference and scroll-dedup history."""
        self._reference_gray = gray
        self._reference_smooth = smooth
        self._reference_ssim_base = _prepare_ssim_base(smooth)
        self._reference_ink = (
            ink_mask
            if ink_mask is not None
            else (_extract_ink_mask(gray, valid_mask, cached_weight=self._valid_blur_weight) & (eroded_valid > 0))
        )
        self._committed_history.append(
            (gray, smooth, _compute_row_gradient_profile(gray, eroded_valid))
        )
        self._pending_stable_candidate = None
        self._pending_stable_gray = None
        self._pending_stable_smooth = None
        self._pending_stable_ink = None
        self._pending_valid_mask = None
        self._small_anchor_evaluated = False
        self._saw_transient_cursor = False

    def flush(self) -> Optional[DetectedKeyframe]:
        """Commit and return any pending stabilized small-stroke keyframe before stream ends."""
        if self._pending_stable_candidate is None:
            return None
        candidate = self._pending_stable_candidate
        assert (
            self._pending_stable_gray is not None
            and self._pending_stable_smooth is not None
            and self._pending_valid_mask is not None
            and self._eroded_valid is not None
        )
        self._commit_state(
            self._pending_stable_gray,
            self._pending_stable_smooth,
            self._pending_valid_mask,
            self._eroded_valid,
            ink_mask=self._pending_stable_ink,
        )
        return candidate

    def _is_covered_by_committed_history(
        self,
        curr_gray: np.ndarray,
        curr_smooth: np.ndarray,
        valid_mask: np.ndarray,
        eroded_valid: np.ndarray,
        *,
        threshold: Optional[float] = None,
    ) -> bool:
        """Return True if all visible ink on ``curr_gray`` was already captured in prior keyframes."""
        if not self._committed_history:
            return False

        eff_threshold = self.change_threshold if threshold is None else threshold
        valid_count = self._eroded_valid_count

        for _hist_gray, hist_smooth, _ in reversed(self._committed_history):
            direct_delta, _ = _compute_visual_delta_from_smooth(
                hist_smooth,
                curr_smooth,
                eroded_valid,
                valid_count,
            )
            if direct_delta <= eff_threshold:
                return True

        eroded_bool = eroded_valid > 0
        total_valid_pixels = max(1, valid_count)
        curr_ink_mask = (
            _extract_ink_mask(curr_gray, valid_mask, cached_weight=self._valid_blur_weight)
            & eroded_bool
        )
        if int(np.count_nonzero(curr_ink_mask)) == 0:
            return True

        curr_profile = _compute_row_gradient_profile(curr_gray, eroded_valid)
        remaining_ink = curr_ink_mask.copy()
        height = curr_gray.shape[0]

        for _hist_gray, hist_smooth, hist_profile in reversed(self._committed_history):
            shifts = [0] + _candidate_vertical_scroll_shifts(hist_profile, curr_profile)
            for dy in shifts:
                if dy >= 0:
                    span = height - dy
                    if span < 16:
                        continue
                    curr_sub = curr_smooth[:span, :]
                    hist_sub = hist_smooth[dy:, :]
                    valid_sub = eroded_bool[:span, :] & eroded_bool[dy:, :]
                    target_slice = slice(0, span)
                else:
                    shift = -dy
                    span = height - shift
                    if span < 16:
                        continue
                    curr_sub = curr_smooth[shift:, :]
                    hist_sub = hist_smooth[:span, :]
                    valid_sub = eroded_bool[shift:, :] & eroded_bool[:span, :]
                    target_slice = slice(shift, height)

                if int(np.count_nonzero(valid_sub)) < int(0.15 * total_valid_pixels):
                    continue

                abs_sub = cv2.absdiff(hist_sub, curr_sub)
                rem_slice = remaining_ink[target_slice, :]
                potential_matches = int(
                    np.count_nonzero(rem_slice & valid_sub & (abs_sub <= 22))
                )
                if potential_matches < _MIN_SMALL_STROKE_PIXELS:
                    continue

                mismatch = ((abs_sub > 22) & valid_sub).astype(np.float32)
                local_mismatch_density = cv2.boxFilter(
                    mismatch,
                    ddepth=-1,
                    ksize=(25, 9),
                    normalize=True,
                )
                matched_region = valid_sub & (local_mismatch_density <= 0.01)
                remaining_ink[target_slice, :][matched_region] = False

                remaining_ratio = float(np.count_nonzero(remaining_ink)) / float(total_valid_pixels)
                if remaining_ratio <= eff_threshold:
                    return True

        return False

    def _fast_mask_frame(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Crop ``board_bbox`` and apply cached exclusion masks without reallocating validity arrays."""
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("Input frame_bgr must be a non-empty numpy array.")
        fh, fw = frame_bgr.shape[:2]
        if self._cached_frame_shape != (fh, fw) or self._cached_valid_mask is None:
            masked_bgr, valid_mask = apply_roi_mask_with_validity(frame_bgr, self.roi_config)
            if self.roi_config.board_bbox is not None:
                cb = self.roi_config.board_bbox.clamp(fw, fh)
                assert cb is not None
                bx1, by1, bx2, by2 = cb.x1, cb.y1, cb.x2, cb.y2
            else:
                bx1, by1, bx2, by2 = 0, 0, fw, fh
            roi_h, roi_w = by2 - by1, bx2 - bx1
            excl_slices: list[tuple[int, int, int, int]] = []
            for excl in self.roi_config.exclude_bboxes:
                rx1 = max(0, excl.x1 - bx1)
                ry1 = max(0, excl.y1 - by1)
                rx2 = min(roi_w, excl.x2 - bx1)
                ry2 = min(roi_h, excl.y2 - by1)
                if rx2 > rx1 and ry2 > ry1:
                    excl_slices.append((ry1, ry2, rx1, rx2))
            self._cached_frame_shape = (fh, fw)
            self._cached_board_slice = (by1, by2, bx1, bx2)
            self._cached_excl_slices = excl_slices
            self._cached_valid_mask = valid_mask
            self._eroded_valid = _erode_valid_mask(valid_mask)
            self._eroded_bool = self._eroded_valid > 0
            self._eroded_valid_count = int(cv2.countNonZero(self._eroded_valid))
            valid_f = (valid_mask > 0).astype(np.float32)
            self._valid_blur_weight = np.maximum(
                np.float32(1e-6),
                cv2.GaussianBlur(valid_f, (21, 21), 4.0),
            )
            return masked_bgr, valid_mask

        assert self._cached_board_slice is not None
        by1, by2, bx1, bx2 = self._cached_board_slice
        masked_bgr = frame_bgr[by1:by2, bx1:bx2].copy()
        for ry1, ry2, rx1, rx2 in self._cached_excl_slices:
            masked_bgr[ry1:ry2, rx1:rx2] = 0
        return masked_bgr, self._cached_valid_mask

    def observe(
        self,
        frame_bgr: np.ndarray,
        *,
        timestamp_sec: float,
        frame_index: int,
    ) -> Optional[DetectedKeyframe]:
        """Process one sampled frame in O(1) memory; return ``DetectedKeyframe`` only when committed."""
        masked_bgr, valid_mask = self._fast_mask_frame(frame_bgr)
        curr_gray = _to_grayscale(masked_bgr)
        curr_smooth = cv2.GaussianBlur(curr_gray, (3, 3), 0.8)

        assert self._eroded_valid is not None and self._eroded_bool is not None
        eroded_valid = self._eroded_valid
        eroded_bool = self._eroded_bool
        valid_count = max(1, self._eroded_valid_count)

        self.frames_observed += 1

        if self._prev_gray is None:
            curr_base = _prepare_ssim_base(curr_smooth)
            self._prev_gray = curr_gray
            self._prev_smooth = curr_smooth
            self._prev_ssim_base = curr_base
            self._stable_anchor_gray = curr_gray
            self._stable_anchor_smooth = curr_smooth
            self._stable_anchor_ssim_base = curr_base
            self._small_anchor_smooth = curr_smooth
            self._stable_start_sec = timestamp_sec
            self._small_stable_start_sec = timestamp_sec
            initial_ink = _compute_ink_density(
                curr_gray,
                valid_mask,
                cached_weight=self._valid_blur_weight,
            )
            if initial_ink <= self.change_threshold:
                self._reference_gray = curr_gray
                self._reference_smooth = curr_smooth
                self._reference_ssim_base = curr_base
                self._reference_ink = np.zeros_like(eroded_bool)
            else:
                self._reference_gray = None
                self._reference_smooth = None
                self._reference_ssim_base = None
                self._reference_ink = None
            return None

        assert (
            self._prev_smooth is not None
            and self._stable_anchor_smooth is not None
            and self._small_anchor_smooth is not None
        )
        prev_gray = self._prev_gray
        prev_smooth = self._prev_smooth
        prev_base = self._prev_ssim_base

        step_delta, step_ssim = _compute_visual_delta_from_smooth(
            prev_smooth,
            curr_smooth,
            eroded_valid,
            valid_count,
            base_a=prev_base,
        )
        # Skip duplicate SSIM computation when stability anchor is the immediately preceding frame
        if self._stable_anchor_gray is prev_gray:
            anchor_delta, anchor_ssim = step_delta, step_ssim
        else:
            if self._stable_anchor_ssim_base is None:
                self._stable_anchor_ssim_base = _prepare_ssim_base(self._stable_anchor_smooth)
            anchor_delta, anchor_ssim = _compute_visual_delta_from_smooth(
                self._stable_anchor_smooth,
                curr_smooth,
                eroded_valid,
                valid_count,
                base_a=self._stable_anchor_ssim_base,
            )

        step_strong_u8 = cv2.bitwise_and(
            cv2.subtract(cv2.absdiff(prev_smooth, curr_smooth), 26),
            eroded_valid,
        )
        step_strong_px = int(cv2.countNonZero(step_strong_u8))
        if self._small_anchor_smooth is prev_smooth:
            small_anchor_strong_px = step_strong_px
        else:
            small_anchor_u8 = cv2.bitwise_and(
                cv2.subtract(cv2.absdiff(self._small_anchor_smooth, curr_smooth), 26),
                eroded_valid,
            )
            small_anchor_strong_px = int(cv2.countNonZero(small_anchor_u8))

        # Detect transient rigid-sprite motion on a padded local patch (fast O(patch) vs full frame)
        if _MIN_SMALL_STROKE_PIXELS <= step_strong_px <= 900:
            diff_bbox = _bbox_of_mask(step_strong_u8)
            if diff_bbox is not None:
                dx, dy_box, dw, dh = diff_bbox
                pad = 24
                py1 = max(0, dy_box - pad)
                py2 = min(curr_gray.shape[0], dy_box + dh + pad)
                px1 = max(0, dx - pad)
                px2 = min(curr_gray.shape[1], dx + dw + pad)
                sub_valid = valid_mask[py1:py2, px1:px2]
                sub_eroded = eroded_bool[py1:py2, px1:px2]
                sub_strong = step_strong_u8[py1:py2, px1:px2] > 0
                prev_sub_ink = _extract_ink_mask(prev_gray[py1:py2, px1:px2], sub_valid) & sub_eroded
                curr_sub_ink = _extract_ink_mask(curr_gray[py1:py2, px1:px2], sub_valid) & sub_eroded
                added_sub = curr_sub_ink & (~prev_sub_ink) & sub_strong
                vanished_sub = prev_sub_ink & (~curr_sub_ink) & sub_strong
                added_step_px = int(np.count_nonzero(added_sub))
                vanished_step_px = int(np.count_nonzero(vanished_sub))
                added_bbox = _bbox_of_mask(added_sub)
                if (
                    12 <= added_step_px <= 450
                    and 12 <= vanished_step_px <= 450
                    and 0.4 <= (added_step_px / float(vanished_step_px)) <= 2.5
                    and added_bbox is not None
                    and added_bbox[2] <= 30
                    and added_bbox[3] <= 36
                ):
                    self._saw_transient_cursor = True
                elif added_step_px >= _MIN_SMALL_STROKE_PIXELS and added_step_px > 2.5 * max(
                    1, vanished_step_px
                ):
                    self._saw_transient_cursor = False

        self._prev_gray = curr_gray
        self._prev_smooth = curr_smooth
        self._prev_ssim_base = None

        # Main board stability depends strictly on stability_threshold so tiny cursor/tick
        # motion (< stability_threshold) never delays committing a full page or fresh scroll.
        is_main_unstable = (
            step_delta >= self.stability_threshold or anchor_delta >= self.stability_threshold
        )
        is_small_unstable = (
            is_main_unstable
            or step_strong_px >= _MIN_SMALL_STROKE_PIXELS
            or small_anchor_strong_px >= _MIN_SMALL_STROKE_PIXELS
        )

        if is_small_unstable:
            self._small_anchor_smooth = curr_smooth
            self._small_stable_start_sec = timestamp_sec
            self._small_anchor_evaluated = False

        if is_main_unstable:
            flushed: Optional[DetectedKeyframe] = None
            if self._pending_stable_candidate is not None:
                assert (
                    self._pending_stable_smooth is not None
                    and self._pending_stable_ink is not None
                )
                pending_ink_total = int(np.count_nonzero(self._pending_stable_ink))
                lost_pending_u8 = cv2.bitwise_and(
                    cv2.subtract(cv2.absdiff(self._pending_stable_smooth, curr_smooth), 26),
                    self._pending_stable_ink.astype(np.uint8) * 255,
                )
                lost_px = int(cv2.countNonZero(lost_pending_u8))
                # Flush when a real scroll/erase/page-switch removes >=12% of pending board ink
                if lost_px >= max(_MIN_SMALL_STROKE_PIXELS, int(0.12 * pending_ink_total)):
                    flushed = self.flush()

            self._stable_anchor_gray = curr_gray
            self._stable_anchor_smooth = curr_smooth
            self._stable_anchor_ssim_base = None
            self._stable_start_sec = timestamp_sec
            return flushed

        stable_elapsed = timestamp_sec - self._stable_start_sec
        if (stable_elapsed + 1e-9) < self.stability_duration_sec:
            return None

        if self._reference_gray is None:
            change_delta = _compute_ink_density(
                curr_gray,
                valid_mask,
                cached_weight=self._valid_blur_weight,
            )
            ssim_to_prev = max(-1.0, 1.0 - change_delta)
            has_big_change = change_delta > self.change_threshold
        else:
            assert self._reference_smooth is not None
            if self._reference_gray is self._stable_anchor_gray:
                change_delta, ssim_to_prev = anchor_delta, anchor_ssim
            elif self._reference_gray is prev_gray:
                change_delta, ssim_to_prev = step_delta, step_ssim
            else:
                if self._reference_ssim_base is None:
                    self._reference_ssim_base = _prepare_ssim_base(self._reference_smooth)
                change_delta, ssim_to_prev = _compute_visual_delta_from_smooth(
                    self._reference_smooth,
                    curr_smooth,
                    eroded_valid,
                    valid_count,
                    base_a=self._reference_ssim_base,
                )
            has_big_change = change_delta > self.change_threshold

        if has_big_change:
            if self._is_covered_by_committed_history(
                curr_gray,
                curr_smooth,
                valid_mask,
                eroded_valid,
                threshold=self.change_threshold,
            ):
                self._reference_gray = curr_gray
                self._reference_smooth = curr_smooth
                self._reference_ssim_base = _prepare_ssim_base(curr_smooth)
                self._reference_ink = (
                    _extract_ink_mask(curr_gray, valid_mask, cached_weight=self._valid_blur_weight)
                    & eroded_bool
                )
                self._pending_stable_candidate = None
                self._saw_transient_cursor = False
                return None

            self._commit_state(curr_gray, curr_smooth, valid_mask, eroded_valid)
            return DetectedKeyframe(
                frame_index=frame_index,
                timestamp_sec=round(timestamp_sec, 4),
                change_score=round(change_delta, 6),
                ssim_to_previous=round(ssim_to_prev, 6),
                stability_duration_sec=round(stable_elapsed, 4),
                masked_bgr=masked_bgr,
            )

        # Sub-threshold change (<= change_threshold): evaluate once per small-stable plateau
        small_stable_elapsed = timestamp_sec - self._small_stable_start_sec
        if self._small_anchor_evaluated or (small_stable_elapsed + 1e-9) < self.stability_duration_sec:
            return None
        self._small_anchor_evaluated = True

        # Sub-threshold change (<= change_threshold): track as pending if genuine small stroke
        if self._reference_gray is None:
            curr_ink = (
                _extract_ink_mask(curr_gray, valid_mask, cached_weight=self._valid_blur_weight)
                & eroded_bool
            )
            added_ink = curr_ink
            added_px = int(np.count_nonzero(added_ink))
            vanished_px = 0
        else:
            assert self._reference_smooth is not None
            strong_ref_u8 = cv2.bitwise_and(
                cv2.subtract(cv2.absdiff(self._reference_smooth, curr_smooth), 26),
                eroded_valid,
            )
            if int(cv2.countNonZero(strong_ref_u8)) < _MIN_SMALL_STROKE_PIXELS:
                return None
            strong_ref_diff = strong_ref_u8 > 0
            if self._reference_ink is None:
                self._reference_ink = (
                    _extract_ink_mask(
                        self._reference_gray,
                        valid_mask,
                        cached_weight=self._valid_blur_weight,
                    )
                    & eroded_bool
                )
            curr_ink = (
                _extract_ink_mask(curr_gray, valid_mask, cached_weight=self._valid_blur_weight)
                & eroded_bool
            )
            added_ink = curr_ink & (~self._reference_ink) & strong_ref_diff
            vanished_ink = self._reference_ink & (~curr_ink) & strong_ref_diff
            added_px = int(np.count_nonzero(added_ink))
            vanished_px = int(np.count_nonzero(vanished_ink))

        if added_px < _MIN_SMALL_STROKE_PIXELS:
            return None

        if _is_mouse_cursor_artifact(
            curr_gray=curr_gray,
            valid_mask=valid_mask,
            cached_weight=self._valid_blur_weight,
            added_ink=added_ink,
            added_px=added_px,
            vanished_px=vanished_px,
            saw_transient_cursor=self._saw_transient_cursor,
        ):
            return None

        # Sub-threshold changes sit on an un-scrolled page, so direct dy=0 comparison suffices
        for _hist_gray, hist_smooth, _ in reversed(self._committed_history):
            hist_strong_u8 = cv2.bitwise_and(
                cv2.subtract(cv2.absdiff(hist_smooth, curr_smooth), 26),
                eroded_valid,
            )
            if int(cv2.countNonZero(hist_strong_u8)) < _MIN_SMALL_STROKE_PIXELS:
                return None

        effective_score = max(change_delta, float(added_px) / float(valid_count))
        self._pending_stable_candidate = DetectedKeyframe(
            frame_index=frame_index,
            timestamp_sec=round(timestamp_sec, 4),
            change_score=round(effective_score, 6),
            ssim_to_previous=round(ssim_to_prev, 6),
            stability_duration_sec=round(small_stable_elapsed, 4),
            masked_bgr=masked_bgr,
        )
        self._pending_stable_gray = curr_gray
        self._pending_stable_smooth = curr_smooth
        self._pending_stable_ink = curr_ink
        self._pending_valid_mask = valid_mask
        return None


def iter_sampled_video_frames(
    video_path: Path | str,
    *,
    sample_fps: float = 1.0,
) -> Iterator[tuple[int, float, np.ndarray]]:
    """Stream video frames at ``sample_fps`` (default 1 FPS) without keeping video in RAM.

    Yields ``(raw_frame_index, timestamp_sec, frame_bgr)``.
    """
    if sample_fps <= 0.0:
        raise ValueError("sample_fps must be > 0.")

    resolved = Path(video_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Video file does not exist: {resolved}")

    capture = cv2.VideoCapture(str(resolved))
    try:
        if not capture.isOpened():
            raise RuntimeError(f"OpenCV could not open video: {resolved}")

        native_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        if native_fps <= 0.0 or native_fps > 240.0 or np.isnan(native_fps):
            native_fps = 25.0

        effective_sample_fps = min(sample_fps, native_fps)
        frame_interval = native_fps / effective_sample_fps

        sample_counter = 0
        target_raw_idx = 0
        raw_idx = 0

        while True:
            grabbed = capture.grab()
            if not grabbed:
                break

            if raw_idx >= target_raw_idx:
                ok, frame_bgr = capture.retrieve()
                if ok and frame_bgr is not None and frame_bgr.size > 0:
                    timestamp_sec = raw_idx / native_fps
                    yield raw_idx, round(timestamp_sec, 4), frame_bgr
                sample_counter += 1
                target_raw_idx = max(
                    raw_idx + 1,
                    int(round(sample_counter * frame_interval)),
                )

            raw_idx += 1
    finally:
        capture.release()


def _save_png_atomic(target_path: Path, image_bgr: np.ndarray) -> Path:
    """Encode ``image_bgr`` to PNG in memory and write atomically to ``target_path``."""
    ok, encoded = cv2.imencode(".png", image_bgr)
    if not ok:
        raise RuntimeError(f"Failed encoding keyframe PNG for {target_path}")
    return atomic_write_bytes(target_path, encoded.tobytes())


class _CachedOCRPayload(BaseModel):
    """Strict validator for per-image OCR cache entries so corrupted files are ignored."""

    model_config = ConfigDict(extra="forbid", strict=True)
    board_latex_lines: list[str]
    problem_statement: Optional[str]
    has_diagram: bool
    annotations: list[str]


def _ocr_cache_path(cache_dir: Path, *, image_bytes: bytes, adapter_identity: str) -> Path:
    """Build deterministic cache path keyed by image SHA-256 and adapter identity."""
    image_sha256 = hashlib.sha256(image_bytes).hexdigest()
    cache_key = hashlib.sha256(
        f"{adapter_identity}:{image_sha256}".encode("utf-8")
    ).hexdigest()
    return cache_dir / f"{cache_key}.json"


def _load_cached_ocr_result(cache_file: Path) -> Optional[OCRResult]:
    """Load and strictly validate a cached ``OCRResult``, returning ``None`` on any corruption."""
    if not cache_file.is_file():
        return None
    try:
        validated = _CachedOCRPayload.model_validate_json(
            cache_file.read_text(encoding="utf-8")
        )
    except Exception:
        return None
    if (
        find_ocr_text_defect(
            board_latex_lines=validated.board_latex_lines,
            problem_statement=validated.problem_statement,
            annotations=validated.annotations,
        )
        is not None
    ):
        return None
    return OCRResult(**validated.model_dump())


def _extract_board_with_cache(
    ocr: BaseOCRAdapter,
    image_path: Path,
    *,
    cache_dir: Path,
) -> OCRResult:
    """Cache per-keyframe OCR results atomically in ``cache_dir`` for real adapters."""
    adapter_identity = getattr(ocr, "identity", None)
    if not isinstance(adapter_identity, str) or not adapter_identity.strip():
        return ocr.extract_board(image_path)

    cache_file = _ocr_cache_path(
        cache_dir,
        image_bytes=Path(image_path).read_bytes(),
        adapter_identity=adapter_identity,
    )
    cached = _load_cached_ocr_result(cache_file)
    if cached is not None:
        return cached

    result = ocr.extract_board(image_path)
    atomic_write_json(cache_file, result)
    return result


class KeyframeOCRStage(BasePipelineStage):
    """Stage 2 implementation: 1-FPS ROI/SSIM stability keyframe filter + Vision OCR diffing."""

    stage_name = "s2_keyframe_ocr"
    # Stage 2 reads video frames directly and does not depend on Stage 1 ASR or chat replay.
    upstream_stages = ()

    def __init__(
        self,
        ocr_adapter: Optional[BaseOCRAdapter] = None,
        settings: Optional[DistillationSettings] = None,
    ) -> None:
        self._ocr_adapter = ocr_adapter
        self._settings = settings

    def compute_input_hash(self, context: PipelineContext) -> str:
        """Fingerprint video SHA-256, ROI mask config, keyframe thresholds, and OCR config."""
        job = context.require_job()
        adapter = self._ocr_adapter
        scripted_sig: Optional[list[dict[str, Any]]] = None
        if isinstance(adapter, MockOCRAdapter) and adapter._scripted is not None:
            scripted_sig = [res.model_dump() for res in adapter._scripted]

        return hash_stage_inputs(
            {
                "stage": self.stage_name,
                "video_sha256": job.video_sha256,
                "roi_config": context.roi_config.model_dump(),
                "sample_fps": context.settings.keyframe_sample_fps,
                "stability_duration_sec": context.settings.keyframe_stability_duration_sec,
                "change_threshold": context.settings.keyframe_change_threshold,
                "stability_threshold": context.settings.keyframe_stability_threshold,
                "ocr_provider": context.settings.ocr_provider,
                "vision_ocr_provider": context.settings.vision_ocr_provider,
                "adapter_type": type(adapter).__qualname__ if adapter is not None else None,
                "scripted_ocr": scripted_sig,
            }
        )

    def load_cached(self, artifact_path: Path) -> KeyframeStageOutput:
        """Load cached ``KeyframeStageOutput`` from JSON and verify saved keyframe PNGs exist."""
        cached = KeyframeStageOutput.model_validate_json(artifact_path.read_text(encoding="utf-8"))
        for kf in cached.keyframes:
            img_path = Path(kf.image_path)
            if not img_path.is_file() or img_path.stat().st_size == 0:
                raise FileNotFoundError(f"Cached keyframe image missing: {img_path}")
        return cached

    def _resolve_ocr_adapter(self) -> BaseOCRAdapter:
        if self._ocr_adapter is not None:
            return self._ocr_adapter
        return MockOCRAdapter()

    def process_frame_stream(
        self,
        frames: Iterator[tuple[int, float, np.ndarray]] | Sequence[tuple[int, float, np.ndarray]],
        *,
        job_id: str,
        frames_output_dir: Path,
        roi_config: Optional[ROIConfig] = None,
        total_video_frames: int = 0,
        settings: Optional[DistillationSettings] = None,
    ) -> tuple[KeyframeStageOutput, list[Path]]:
        """Run streaming keyframe detection + OCR over ``(frame_index, timestamp_sec, frame_bgr)``."""
        explicit_settings = settings or self._settings
        effective_settings = explicit_settings or DistillationSettings()
        ocr_cache_dir = (
            explicit_settings.workspace_dir
            if explicit_settings is not None
            else frames_output_dir.parent
        ) / "ocr_cache"
        detector = KeyframeStabilityDetector(
            roi_config=roi_config,
            stability_duration_sec=effective_settings.keyframe_stability_duration_sec,
            change_threshold=effective_settings.keyframe_change_threshold,
            stability_threshold=effective_settings.keyframe_stability_threshold,
        )
        ocr = self._resolve_ocr_adapter()

        job_frames_dir = frames_output_dir / job_id
        job_frames_dir.mkdir(parents=True, exist_ok=True)
        for stale_png in job_frames_dir.glob("kf_*.png"):
            stale_png.unlink(missing_ok=True)

        keyframes: list[KeyframeState] = []
        saved_image_paths: list[Path] = []
        previous_latex_lines: list[str] = []
        seen_latex_counts: Counter[str] = Counter()

        def _record_detected(detected: DetectedKeyframe) -> None:
            nonlocal previous_latex_lines
            kf_number = len(keyframes) + 1
            keyframe_id = f"kf_{kf_number:04d}"
            image_path = job_frames_dir / f"{keyframe_id}_f{detected.frame_index:06d}.png"
            _save_png_atomic(image_path, detected.masked_bgr)
            saved_image_paths.append(image_path)

            ocr_result = _extract_board_with_cache(
                ocr,
                image_path,
                cache_dir=ocr_cache_dir,
            )
            cleaned_lines = [line.strip() for line in ocr_result.board_latex_lines if line.strip()]
            newly_written = compute_newly_written_latex(
                previous_latex_lines,
                cleaned_lines,
                seen_counts=seen_latex_counts,
            )
            previous_latex_lines = cleaned_lines

            keyframes.append(
                KeyframeState(
                    keyframe_id=keyframe_id,
                    frame_index=detected.frame_index,
                    timestamp_sec=detected.timestamp_sec,
                    image_path=str(image_path.resolve()),
                    change_score=detected.change_score,
                    ssim_to_previous=detected.ssim_to_previous,
                    stability_duration_sec=detected.stability_duration_sec,
                    board_latex_lines=cleaned_lines,
                    full_board_latex="\n".join(cleaned_lines),
                    newly_written_latex=newly_written,
                    problem_statement=ocr_result.problem_statement,
                    has_diagram=ocr_result.has_diagram,
                    annotations=ocr_result.annotations,
                )
            )

        for frame_idx, timestamp_sec, frame_bgr in frames:
            detected = detector.observe(
                frame_bgr,
                timestamp_sec=timestamp_sec,
                frame_index=frame_idx,
            )
            if detected is not None:
                _record_detected(detected)

        trailing_stable = detector.flush()
        if trailing_stable is not None:
            _record_detected(trailing_stable)

        sampled_count = detector.frames_observed
        effective_total_frames = max(total_video_frames, sampled_count)
        reduction_ratio = (
            round(max(0.0, 1.0 - (len(keyframes) / float(sampled_count))), 6)
            if sampled_count > 0
            else 0.0
        )

        output = KeyframeStageOutput(
            job_id=job_id,
            total_video_frames=effective_total_frames,
            total_frames_sampled=sampled_count,
            keyframes=keyframes,
            reduction_ratio=reduction_ratio,
        )
        return output, saved_image_paths

    def execute(self, context: PipelineContext) -> StageExecutionResult:
        """Stream video at 1 FPS, detect stable board keyframes, and run Vision OCR."""
        job = context.require_job()
        ingest_artifact = context.artifacts.get("s0_ingest")
        total_video_frames = 0
        if isinstance(ingest_artifact, IngestArtifact):
            video_path = Path(ingest_artifact.video_path)
            total_video_frames = ingest_artifact.metadata.frame_count
        else:
            video_path = context.video_path
            if job.metadata is not None:
                total_video_frames = job.metadata.frame_count
        # Always use the current run's roi_config rather than a cached Stage 0 snapshot
        roi_cfg = context.roi_config

        frame_iter = iter_sampled_video_frames(
            video_path,
            sample_fps=context.settings.keyframe_sample_fps,
        )
        output, saved_images = self.process_frame_stream(
            frame_iter,
            job_id=job.job_id,
            frames_output_dir=context.settings.frames_dir,
            roi_config=roi_cfg,
            total_video_frames=total_video_frames,
            settings=context.settings,
        )
        artifact_path = context.stage_artifact_path(self.stage_name)
        return StageExecutionResult(
            artifact=output,
            artifact_path=artifact_path,
            extra_artifacts=saved_images,
        )

    def run(
        self,
        *,
        job_id: str,
        video_path: Path | str,
        roi_config: Optional[ROIConfig] = None,
        settings: Optional[DistillationSettings] = None,
    ) -> KeyframeStageOutput:
        """Standalone convenience runner for Stage 2 on a video file."""
        effective_settings = settings or self._settings or DistillationSettings()
        effective_settings.ensure_workspace_dirs()
        frame_iter = iter_sampled_video_frames(
            video_path,
            sample_fps=effective_settings.keyframe_sample_fps,
        )
        output, _ = self.process_frame_stream(
            frame_iter,
            job_id=job_id,
            frames_output_dir=effective_settings.frames_dir,
            roi_config=roi_config,
            settings=effective_settings,
        )
        return output
