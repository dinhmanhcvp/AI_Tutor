"""Shared synthetic media fixtures for fast, zero-cost offline distillation tests."""

from __future__ import annotations

import math
import struct
import subprocess
import sys
import wave
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from distillation.config import DistillationSettings, resolve_ffmpeg_binary  # noqa: E402


def write_sine_wav(
    wav_path: Path,
    *,
    duration_sec: float = 4.0,
    sample_rate: int = 22050,
    freq_hz: float = 440.0,
) -> Path:
    """Generate a short deterministic mono 16-bit PCM sine wave WAV file."""
    total_samples = max(1, int(round(duration_sec * sample_rate)))
    samples = bytearray()
    for idx in range(total_samples):
        t = idx / float(sample_rate)
        amp = int(12000.0 * math.sin(2.0 * math.pi * freq_hz * t))
        samples.extend(struct.pack("<h", amp))

    wav_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(wav_path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(bytes(samples))
    return wav_path


def render_board_frame(
    lines: list[str],
    *,
    width: int = 480,
    height: int = 320,
    webcam_seed: Optional[int] = None,
    webcam_box: tuple[int, int, int, int] = (340, 200, 470, 310),
    hand_rect: Optional[tuple[int, int, int, int]] = None,
) -> np.ndarray:
    """Render a synthetic whiteboard BGR frame with optional moving webcam & hand occlusion."""
    frame = np.full((height, width, 3), 245, dtype=np.uint8)

    for idx, text in enumerate(lines):
        y_pos = 55 + idx * 55
        cv2.putText(
            frame,
            text,
            (25, y_pos),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (15, 15, 20),
            2,
            cv2.LINE_AA,
        )

    if hand_rect is not None:
        hx1, hy1, hx2, hy2 = hand_rect
        cv2.rectangle(frame, (hx1, hy1), (hx2, hy2), (60, 110, 180), -1)

    if webcam_seed is not None:
        wx1, wy1, wx2, wy2 = webcam_box
        rng = np.random.default_rng(webcam_seed)
        noise = rng.integers(0, 256, size=(wy2 - wy1, wx2 - wx1, 3), dtype=np.uint8)
        frame[wy1:wy2, wx1:wx2] = noise

    return frame


def synthesize_lecture_mp4(
    output_mp4: Path,
    *,
    with_audio: bool = True,
    fps: float = 2.0,
    duration_sec: int = 6,
    width: int = 480,
    height: int = 320,
) -> Path:
    """Create a short synthetic lecture MP4 in ``tmp_path`` with progressive board lines."""
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    raw_video_path = output_mp4.parent / f".raw_{output_mp4.stem}.avi"
    total_frames = max(2, int(round(duration_sec * fps)))

    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(raw_video_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"OpenCV VideoWriter failed opening {raw_video_path}")

    try:
        for idx in range(total_frames):
            t_sec = idx / fps
            if t_sec < 2.5:
                lines = ["sqrt(2x - 1) = x - 2"]
            else:
                lines = ["sqrt(2x - 1) = x - 2", "x >= 2, x^2 - 6x + 5 = 0"]
            frame = render_board_frame(
                lines,
                width=width,
                height=height,
                webcam_seed=1000 + idx,
            )
            writer.write(frame)
    finally:
        writer.release()

    ffmpeg_bin = resolve_ffmpeg_binary()
    if with_audio:
        src_wav = output_mp4.parent / f".tone_{output_mp4.stem}.wav"
        write_sine_wav(src_wav, duration_sec=float(duration_sec))
        cmd = [
            ffmpeg_bin,
            "-hide_banner",
            "-nostdin",
            "-y",
            "-i",
            str(raw_video_path),
            "-i",
            str(src_wav),
            "-c:v",
            "mpeg4",
            "-q:v",
            "3",
            "-c:a",
            "aac",
            "-shortest",
            str(output_mp4),
        ]
    else:
        cmd = [
            ffmpeg_bin,
            "-hide_banner",
            "-nostdin",
            "-y",
            "-i",
            str(raw_video_path),
            "-an",
            "-c:v",
            "mpeg4",
            "-q:v",
            "3",
            str(output_mp4),
        ]

    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=60.0,
    )
    raw_video_path.unlink(missing_ok=True)
    if with_audio:
        (output_mp4.parent / f".tone_{output_mp4.stem}.wav").unlink(missing_ok=True)

    if proc.returncode != 0:
        raise RuntimeError(f"Failed synthesizing test MP4: {proc.stderr}")
    return output_mp4


def make_test_settings(tmp_path: Path) -> DistillationSettings:
    """Build isolated ``DistillationSettings`` rooted inside ``tmp_path``."""
    workspace = tmp_path / "workspace"
    distilled_out = tmp_path / "distilled_out"
    return DistillationSettings(
        app_mode="mock",
        workspace_dir=workspace,
        distilled_output_dir=distilled_out,
        asr_provider="mock",
        ocr_provider="mock",
    )
