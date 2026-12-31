"""Tests for Stage 2 smart keyframe deduplication, ROI masking, SSIM, and LaTeX diffing."""

from __future__ import annotations

from pathlib import Path
import time

import cv2
import numpy as np
import pytest

from distillation.adapters.ocr import MockOCRAdapter
from distillation.schemas.raw import BoundingBox, OCRResult, ROIConfig
from distillation.stages import s2_keyframe_ocr as s2_mod
from distillation.stages.s2_keyframe_ocr import (
    KeyframeOCRStage,
    KeyframeStabilityDetector,
    apply_roi_mask,
    compute_newly_written_latex,
    compute_ssim,
    iter_sampled_video_frames,
)
from distillation.tests.conftest import (
    make_test_settings,
    render_board_frame,
    synthesize_lecture_mp4,
)


def _build_60_frame_lecture_sequence() -> tuple[list[tuple[int, float, np.ndarray]], ROIConfig]:
    """Build 60 frames at 1 FPS simulating 3 progressive equations + constant webcam motion.

    Timeline (1 FPS, t = 0..59s):
      - t = 0..3:   Blank whiteboard (webcam moving violently every second)
      - t = 4..6:   Teacher actively writing Line 1 + hand moving (unstable every second)
      - t = 7..21:  Line 1 finished and stable on board
      - t = 22..24: Teacher actively writing Line 2 + hand moving (unstable every second)
      - t = 25..40: Lines 1..2 finished and stable on board
      - t = 41..43: Teacher actively writing Line 3 + hand moving (unstable every second)
      - t = 44..59: Lines 1..3 finished and stable on board
    """
    width, height = 640, 480
    webcam_box = (450, 310, 625, 465)
    roi_cfg = ROIConfig(
        board_bbox=BoundingBox(x1=10, y1=10, x2=630, y2=470),
        exclude_bboxes=[BoundingBox(x1=450, y1=310, x2=625, y2=465)],
    )

    line_1 = "sqrt(2x - 1) = x - 2"
    line_2 = "DK: x >= 2, 2x - 1 = (x - 2)^2"
    line_3 = "x^2 - 6x + 5 = 0 => x = 5"

    frames: list[tuple[int, float, np.ndarray]] = []
    for t in range(60):
        hand: tuple[int, int, int, int] | None = None
        if t < 4:
            lines: list[str] = []
        elif t == 4:
            lines = ["sqrt(2x"]
            hand = (110, 30, 175, 85)
        elif t == 5:
            lines = ["sqrt(2x - 1) ="]
            hand = (210, 30, 275, 85)
        elif t == 6:
            lines = [line_1]
            hand = (310, 30, 375, 85)
        elif t <= 21:
            lines = [line_1]
        elif t == 22:
            lines = [line_1, "DK: x >= 2"]
            hand = (160, 85, 225, 140)
        elif t == 23:
            lines = [line_1, "DK: x >= 2, 2x - 1 ="]
            hand = (280, 85, 345, 140)
        elif t == 24:
            lines = [line_1, line_2]
            hand = (390, 85, 445, 140)
        elif t <= 40:
            lines = [line_1, line_2]
        elif t == 41:
            lines = [line_1, line_2, "x^2 - 6x"]
            hand = (140, 140, 210, 195)
        elif t == 42:
            lines = [line_1, line_2, "x^2 - 6x + 5 = 0"]
            hand = (260, 140, 330, 195)
        elif t == 43:
            lines = [line_1, line_2, line_3]
            hand = (370, 140, 440, 195)
        else:
            lines = [line_1, line_2, line_3]

        frame = render_board_frame(
            lines,
            width=width,
            height=height,
            webcam_seed=5000 + t,
            webcam_box=webcam_box,
            hand_rect=hand,
        )
        frames.append((t, float(t), frame))

    return frames, roi_cfg


def test_keyframe_dedup_60_frames_reduces_at_least_85_percent_and_waits_for_stability(
    tmp_path: Path,
) -> None:
    """Verify >=85% keyframe reduction, webcam exclusion, and 1.5s stability gate on 60 frames."""
    frames, roi_cfg = _build_60_frame_lecture_sequence()
    settings = make_test_settings(tmp_path)

    scripted_ocr = [
        OCRResult(
            board_latex_lines=[r"\sqrt{2x - 1} = x - 2"],
            problem_statement=r"\sqrt{2x - 1} = x - 2",
        ),
        OCRResult(
            board_latex_lines=[
                r"\sqrt{2x - 1} = x - 2",
                r"x \ge 2, \quad 2x - 1 = (x - 2)^2",
            ],
            problem_statement=r"\sqrt{2x - 1} = x - 2",
        ),
        OCRResult(
            board_latex_lines=[
                r"\sqrt{2x - 1} = x - 2",
                r"x \ge 2, \quad 2x - 1 = (x - 2)^2",
                r"x^2 - 6x + 5 = 0 \Rightarrow x = 5",
            ],
            problem_statement=r"\sqrt{2x - 1} = x - 2",
        ),
    ]
    ocr_adapter = MockOCRAdapter(scripted_results=scripted_ocr)
    stage = KeyframeOCRStage(ocr_adapter=ocr_adapter, settings=settings)

    output, saved_paths = stage.process_frame_stream(
        iter(frames),
        job_id="job_dedup_60",
        frames_output_dir=settings.frames_dir,
        roi_config=roi_cfg,
        total_video_frames=60,
        settings=settings,
    )

    assert output.total_frames_sampled == 60
    assert len(output.keyframes) == 3
    assert output.reduction_ratio >= 0.85
    assert output.reduction_ratio == 0.95
    assert ocr_adapter.call_count == 3
    assert len(saved_paths) == 3

    # Line 1 stabilizes at t=7 -> 1.5s stability elapsed at t=9 (9.0 - 7.0 = 2.0s >= 1.5s)
    # Line 2 stabilizes at t=25 -> 1.5s stability elapsed at t=27
    # Line 3 stabilizes at t=44 -> 1.5s stability elapsed at t=46
    committed_timestamps = [kf.timestamp_sec for kf in output.keyframes]
    assert committed_timestamps == [9.0, 27.0, 46.0]

    unstable_windows = {4.0, 5.0, 6.0, 22.0, 23.0, 24.0, 41.0, 42.0, 43.0}
    assert unstable_windows.isdisjoint(set(committed_timestamps))

    for kf in output.keyframes:
        assert kf.stability_duration_sec >= 1.5
        img = cv2.imread(kf.image_path, cv2.IMREAD_COLOR)
        assert img is not None
        # Webcam box (450..625, 310..465) shifted by board_bbox origin (10, 10) -> (440..615, 300..455)
        webcam_region = img[300:455, 440:615]
        assert int(np.max(webcam_region)) == 0

    assert output.keyframes[0].newly_written_latex == [r"\sqrt{2x - 1} = x - 2"]
    assert output.keyframes[1].newly_written_latex == [r"x \ge 2, \quad 2x - 1 = (x - 2)^2"]
    assert output.keyframes[2].newly_written_latex == [r"x^2 - 6x + 5 = 0 \Rightarrow x = 5"]


def test_dynamic_webcam_without_board_writing_triggers_zero_keyframes(tmp_path: Path) -> None:
    """Continuous motion inside exclude_bboxes alone must never emit any keyframe."""
    roi_cfg = ROIConfig(
        board_bbox=BoundingBox(x1=0, y1=0, x2=480, y2=320),
        exclude_bboxes=[BoundingBox(x1=320, y1=180, x2=475, y2=315)],
    )
    settings = make_test_settings(tmp_path)
    ocr_adapter = MockOCRAdapter()
    stage = KeyframeOCRStage(ocr_adapter=ocr_adapter, settings=settings)

    # 30 seconds of blank board while webcam pixels change randomly on every frame
    frames = [
        (
            t,
            float(t),
            render_board_frame(
                [],
                width=480,
                height=320,
                webcam_seed=9000 + t,
                webcam_box=(320, 180, 475, 315),
            ),
        )
        for t in range(30)
    ]

    output, saved_paths = stage.process_frame_stream(
        iter(frames),
        job_id="job_webcam_only",
        frames_output_dir=settings.frames_dir,
        roi_config=roi_cfg,
        settings=settings,
    )

    assert output.total_frames_sampled == 30
    assert output.keyframes == []
    assert saved_paths == []
    assert ocr_adapter.call_count == 0
    assert output.reduction_ratio == 1.0


def test_ssim_roi_mask_and_newly_written_latex_helpers() -> None:
    """Unit-test custom OpenCV/NumPy SSIM, ROI masking, and multiset LaTeX diffing."""
    img_a = render_board_frame(["x + 1 = 0"], width=320, height=240)
    img_b = img_a.copy()
    img_c = render_board_frame(["x + 1 = 0", "x = -1"], width=320, height=240)

    assert compute_ssim(img_a, img_b) == 1.0
    ssim_ac = compute_ssim(img_a, img_c)
    assert 0.80 < ssim_ac < 0.999

    roi_cfg = ROIConfig(
        board_bbox=BoundingBox(x1=10, y1=10, x2=300, y2=220),
        exclude_bboxes=[BoundingBox(x1=200, y1=150, x2=295, y2=215)],
    )
    masked = apply_roi_mask(img_c, roi_cfg)
    assert masked.shape == (210, 290, 3)
    assert int(np.max(masked[140:205, 190:285])) == 0

    diff = compute_newly_written_latex(
        [r"x - 2 \ge 0", r"2x - 1 = (x - 2)^2"],
        [r"x - 2 \ge 0", r"2x - 1  =  (x - 2)^2", r"x^2 - 6x + 5 = 0"],
    )
    assert diff == [r"x^2 - 6x + 5 = 0"]


def test_1fps_video_sampling_from_higher_fps_mp4(tmp_path: Path) -> None:
    """Verify 10-FPS video is streamed at 1 FPS without loading all frames and computes newly_written_latex."""
    video_path = synthesize_lecture_mp4(
        tmp_path / "ten_fps.mp4",
        with_audio=False,
        fps=10.0,
        duration_sec=6,
    )
    sampled_meta = [(idx, ts) for idx, ts, _frame in iter_sampled_video_frames(video_path, sample_fps=1.0)]
    assert len(sampled_meta) == 6
    assert [idx for idx, _ in sampled_meta] == [0, 10, 20, 30, 40, 50]

    settings = make_test_settings(tmp_path)
    roi_cfg = ROIConfig(
        board_bbox=BoundingBox(x1=0, y1=0, x2=480, y2=320),
        exclude_bboxes=[BoundingBox(x1=340, y1=200, x2=470, y2=310)],
    )
    stage = KeyframeOCRStage(ocr_adapter=MockOCRAdapter(), settings=settings)
    output = stage.run(
        job_id="job_10fps",
        video_path=video_path,
        roi_config=roi_cfg,
        settings=settings,
    )
    assert output.total_frames_sampled == 6
    assert len(output.keyframes) == 2
    assert len(output.keyframes[0].newly_written_latex) >= 1
    assert len(output.keyframes[1].newly_written_latex) == 1


def _render_scrollable_worksheet_viewport(
    *,
    scroll_y: int,
    include_top_annotation: bool = False,
    webcam_seed: int = 1,
    viewport_w: int = 640,
    viewport_h: int = 400,
) -> np.ndarray:
    """Render a 640x400 screen viewport of a tall worksheet with fixed top toolbar & webcam."""
    page_h = 820
    canvas = np.full((page_h, viewport_w, 3), 246, dtype=np.uint8)

    # Tall worksheet lines laid out vertically on the scrollable document
    worksheet_items: list[tuple[int, str]] = [
        (110, "Cau 1: x = 4cos(2pi*t) (cm)"),
        (210, "Buoc 1: A = 4 cm, omega = 2pi rad/s"),
        (430, "Buoc 2: v_max = omega * A = 8pi cm/s"),
    ]
    if include_top_annotation:
        worksheet_items.append((285, "=> Ket luan: Chon dap an C"))

    for y_doc, text in worksheet_items:
        cv2.putText(
            canvas,
            text,
            (30, y_doc),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (18, 18, 24),
            2,
            cv2.LINE_AA,
        )

    clamped_y = max(0, min(scroll_y, page_h - viewport_h))
    viewport = canvas[clamped_y : clamped_y + viewport_h, :].copy()

    # Fixed top app toolbar (0..45) with dynamic clock/cursor jitter that must be excluded
    viewport[0:45, :] = 55
    cv2.putText(
        viewport,
        f"PDF Viewer - t={webcam_seed}",
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (230, 230, 230),
        1,
        cv2.LINE_AA,
    )

    # Fixed bottom-right webcam overlay (460..635, 260..395) with continuous random motion
    rng = np.random.default_rng(webcam_seed)
    viewport[260:395, 460:635] = rng.integers(0, 256, size=(135, 175, 3), dtype=np.uint8)
    return viewport


def test_page_scroll_up_and_down_avoids_duplicate_keyframes_and_old_latex_repeats(
    tmp_path: Path,
) -> None:
    """Scrolling down and back up/down must not emit duplicate keyframes or re-report old LaTeX."""
    roi_cfg = ROIConfig(
        board_bbox=BoundingBox(x1=0, y1=0, x2=640, y2=400),
        exclude_bboxes=[
            BoundingBox(x1=0, y1=0, x2=640, y2=45),
            BoundingBox(x1=460, y1=260, x2=635, y2=395),
        ],
    )

    latex_q1 = r"\text{Câu 1: } x = 4\cos(2\pi t)\text{ (cm)}"
    latex_s1 = r"A = 4\text{ cm}, \quad \omega = 2\pi\text{ rad/s}"
    latex_s2 = r"v_{\max} = \omega A = 8\pi\text{ cm/s}"
    latex_conclusion = r"\Rightarrow \text{Chọn đáp án C}"

    frames: list[tuple[int, float, np.ndarray]] = []
    for t in range(32):
        # Phase 1 (t=0..5): Top view (scroll_y=0) showing [Q1, Step 1]
        if t <= 5:
            sy, add_note = 0, False
        # Phase 2 (t=6..12): Scroll down at t=6 (sy=85), settle at sy=165 (t=7..12) showing [Step 1, Step 2]
        elif t == 6:
            sy, add_note = 85, False
        elif t <= 12:
            sy, add_note = 165, False
        # Phase 3 (t=13..18): Scroll BACK UP near top (imperfect wheel offset sy=18) showing [Q1, Step 1]
        elif t == 13:
            sy, add_note = 95, False
        elif t <= 18:
            sy, add_note = 18, False
        # Phase 4 (t=19..24): Scroll BACK DOWN (offset sy=152) showing [Step 1, Step 2] again
        elif t == 19:
            sy, add_note = 90, False
        elif t <= 24:
            sy, add_note = 152, False
        # Phase 5 (t=25..31): Scroll UP to top (sy=0) AND teacher writes new conclusion under Step 1
        elif t == 25:
            sy, add_note = 70, False
        elif t == 26:
            sy, add_note = 0, False
        else:
            sy, add_note = 0, True

        frames.append(
            (
                t,
                float(t),
                _render_scrollable_worksheet_viewport(
                    scroll_y=sy,
                    include_top_annotation=add_note,
                    webcam_seed=7000 + t,
                ),
            )
        )

    # Expected committed keyframes:
    # 1) Phase 1 top view [Q1, Step 1]
    # 2) Phase 2 scrolled-down view [Step 1, Step 2]
    # (Phase 3 scroll-up & Phase 4 scroll-down are already-seen views -> 0 keyframes!)
    # 3) Phase 5 top view with new annotation [Q1, Step 1, Conclusion]
    scripted_ocr = [
        OCRResult(board_latex_lines=[latex_q1, latex_s1], problem_statement=latex_q1),
        OCRResult(board_latex_lines=[latex_s1, latex_s2]),
        OCRResult(board_latex_lines=[latex_q1, latex_s1, latex_conclusion], problem_statement=latex_q1),
    ]
    ocr_adapter = MockOCRAdapter(scripted_results=scripted_ocr)
    settings = make_test_settings(tmp_path)
    stage = KeyframeOCRStage(ocr_adapter=ocr_adapter, settings=settings)

    output, _ = stage.process_frame_stream(
        iter(frames),
        job_id="job_scroll_up_down",
        frames_output_dir=settings.frames_dir,
        roi_config=roi_cfg,
        total_video_frames=len(frames),
        settings=settings,
    )

    # Phases 3 & 4 (t=13..24) must NOT trigger any duplicate keyframe or OCR call
    assert len(output.keyframes) == 3
    assert ocr_adapter.call_count == 3
    committed_ts = [kf.timestamp_sec for kf in output.keyframes]
    assert all(not (13.0 <= ts <= 24.0) for ts in committed_ts)

    # Verify newly_written_latex never re-reports old content (even latex_q1 after scrolling off and back!)
    assert output.keyframes[0].newly_written_latex == [latex_q1, latex_s1]
    assert output.keyframes[1].newly_written_latex == [latex_s2]
    assert output.keyframes[2].newly_written_latex == [latex_conclusion]


def _render_1152x720_page(
    *,
    alt_page: bool = False,
    small_note: bool = False,
    cursor_pos: tuple[int, int] | None = None,
    tiny_tick_idx: int | None = None,
) -> np.ndarray:
    """Render a 1152x720 lecture frame pre-filled with text plus optional small note or cursor."""
    frame = np.full((720, 1152, 3), 245, dtype=np.uint8)
    for idx in range(8):
        label = f"Trang 2 dong {idx}: F = m*a_{idx}" if alt_page else f"Cau {idx + 1}: x = {idx * 17 + 5}"
        cv2.putText(
            frame,
            label,
            (40, 130 + idx * 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.95,
            (20, 20, 24),
            2,
        )
    if small_note:
        cv2.putText(
            frame,
            "=> -8a",
            (700, 610),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (160, 55, 20),
            2,
        )
    if tiny_tick_idx is not None:
        tx = 520 + (tiny_tick_idx % 6) * 28
        ty = 135 + (tiny_tick_idx % 4) * 60
        cv2.line(frame, (tx, ty), (tx + 9, ty - 7), (180, 40, 30), 2)
    if cursor_pos is not None:
        cx, cy = cursor_pos
        poly = np.array([(cx, cy), (cx + 10, cy + 10), (cx, cy + 14)], dtype=np.int32)
        cv2.fillPoly(frame, [poly], (0, 200, 220))
    return frame


def test_small_subthreshold_stroke_flushes_before_end_or_page_change_ignoring_cursor(
    tmp_path: Path,
) -> None:
    """Regression (Round 1 #4): commit stabilized sub-threshold stroke at end/switch; ignore cursor."""
    settings = make_test_settings(tmp_path)
    base_page = _render_1152x720_page()
    with_small_note = _render_1152x720_page(small_note=True)
    next_page = _render_1152x720_page(alt_page=True)

    # 1) End of video after stabilized small stroke -> 2 keyframes
    seq_end = [base_page] * 4 + [with_small_note] * 4
    out_end, _ = KeyframeOCRStage(ocr_adapter=MockOCRAdapter(), settings=settings).process_frame_stream(
        [(i, float(i), f) for i, f in enumerate(seq_end)],
        job_id="small_end",
        frames_output_dir=settings.frames_dir,
        settings=settings,
    )
    assert len(out_end.keyframes) == 2
    assert out_end.keyframes[1].change_score < settings.keyframe_change_threshold

    # 2) Page switch right after stabilized small stroke -> 3 keyframes
    seq_switch = [base_page] * 4 + [with_small_note] * 4 + [next_page] * 4
    out_switch, _ = KeyframeOCRStage(
        ocr_adapter=MockOCRAdapter(),
        settings=settings,
    ).process_frame_stream(
        [(i, float(i), f) for i, f in enumerate(seq_switch)],
        job_id="small_switch",
        frames_output_dir=settings.frames_dir,
        settings=settings,
    )
    assert len(out_switch.keyframes) == 3

    # 3) Mouse cursor glides and parks without writing new ink -> only 1 keyframe
    seq_cursor = (
        [base_page] * 4
        + [_render_1152x720_page(cursor_pos=(500 + i * 22, 310)) for i in range(3)]
        + [_render_1152x720_page(cursor_pos=(566, 310))] * 4
    )
    out_cursor, _ = KeyframeOCRStage(
        ocr_adapter=MockOCRAdapter(),
        settings=settings,
    ).process_frame_stream(
        [(i, float(i), f) for i, f in enumerate(seq_cursor)],
        job_id="cursor_only",
        frames_output_dir=settings.frames_dir,
        settings=settings,
    )
    assert len(out_cursor.keyframes) == 1


def test_ssim_float32_under_80ms_at_1152x720_and_skips_duplicate_anchor_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression (Round 1 #5): 1152x720 SSIM under 0.08s/frame and no duplicate anchor eval."""
    frame_a = _render_1152x720_page()
    frame_b = _render_1152x720_page(small_note=True)

    # Warm-up 1 call then time 6 calls on 1152x720
    _ = compute_ssim(frame_a, frame_b)
    start = time.perf_counter()
    for _ in range(6):
        score = compute_ssim(frame_a, frame_b)
    elapsed_per_call = (time.perf_counter() - start) / 6.0
    assert 0.90 < score < 1.0
    assert elapsed_per_call < 0.08

    # Verify duplicate delta calculation is skipped when _stable_anchor_gray is _prev_gray
    call_counter = 0
    orig_delta_fn = s2_mod._compute_visual_delta_from_smooth

    def counting_delta(*args: object, **kwargs: object) -> tuple[float, float]:
        nonlocal call_counter
        call_counter += 1
        return orig_delta_fn(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(s2_mod, "_compute_visual_delta_from_smooth", counting_delta)
    detector = KeyframeStabilityDetector()
    detector.observe(frame_a, timestamp_sec=0.0, frame_index=0)
    # On frame 1, _stable_anchor_gray is frame 0 == _prev_gray -> must evaluate delta only ONCE
    detector.observe(frame_b, timestamp_sec=1.0, frame_index=1)
    assert call_counter == 1


def test_prefilled_board_with_continuous_cursor_and_tiny_ticks_commits_early(
    tmp_path: Path,
) -> None:
    """Regression (Round 2 #1): pre-filled board + continuous cursor/tiny ticks must commit at ~2s."""
    settings = make_test_settings(tmp_path)
    frames: list[tuple[int, float, np.ndarray]] = []

    # t = 0..9s: Page 1 already full of text while cursor & tiny marks change every single second
    for t in range(10):
        frames.append(
            (
                t,
                float(t),
                _render_1152x720_page(
                    alt_page=False,
                    cursor_pos=(420 + t * 25, 220 + (t % 3) * 18),
                    tiny_tick_idx=t,
                ),
            )
        )
    # t = 10..16s: Page 2 scrolled in while cursor keeps moving every second
    for t in range(10, 17):
        frames.append(
            (
                t,
                float(t),
                _render_1152x720_page(
                    alt_page=True,
                    cursor_pos=(450 + (t - 10) * 24, 260 + (t % 2) * 16),
                ),
            )
        )

    out, _ = KeyframeOCRStage(ocr_adapter=MockOCRAdapter(), settings=settings).process_frame_stream(
        frames,
        job_id="early_commit_under_cursor_noise",
        frames_output_dir=settings.frames_dir,
        settings=settings,
    )

    timestamps = [kf.timestamp_sec for kf in out.keyframes]
    assert len(timestamps) >= 2
    # First keyframe on pre-filled board must commit right at 2.0s (never delayed to end of phase)
    assert timestamps[0] <= 3.0
    assert timestamps[0] == 2.0
    # Second page (scrolled at t=10.0s) must commit within 3s (at t=12.0s)
    assert any(11.5 <= ts <= 13.0 for ts in timestamps[1:])



