"""Stage 1: Vietnamese ASR adapters (Mock & lazy faster-whisper) and prosody telemetry."""

from __future__ import annotations

import gc
import sys
import wave
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Optional

from distillation.config import DistillationSettings
from distillation.schemas.raw import (
    ASRStageOutput,
    IngestArtifact,
    ProsodyStats,
    TranscriptSegment,
    TranscriptWord,
)
from distillation.stages.base import (
    BasePipelineStage,
    PipelineContext,
    StageExecutionResult,
    hash_stage_inputs,
)

_QUESTION_ENDINGS: tuple[str, ...] = ("?", "？")


def _count_spoken_words(text: str) -> int:
    """Count spoken word tokens excluding standalone punctuation marks."""
    return sum(1 for token in text.split() if any(ch.isalnum() for ch in token))


def _is_question_text(text: str) -> bool:
    """Return True when an utterance ends with an explicit question mark."""
    return text.rstrip().endswith(_QUESTION_ENDINGS)


def _synthesize_words_for_segment(
    text: str,
    start_sec: float,
    end_sec: float,
) -> list[TranscriptWord]:
    """Distribute word-level timestamps evenly across ``[start_sec, end_sec]``."""
    tokens = [tok for tok in text.split() if tok]
    if not tokens:
        return []
    span = max(0.0, end_sec - start_sec)
    step = span / len(tokens)
    words: list[TranscriptWord] = []
    for idx, token in enumerate(tokens):
        w_start = round(start_sec + idx * step, 4)
        w_end = round(end_sec if idx == len(tokens) - 1 else start_sec + (idx + 1) * step, 4)
        words.append(
            TranscriptWord(
                word=token,
                start_sec=w_start,
                end_sec=max(w_start, w_end),
                probability=0.98,
            )
        )
    return words


class BaseASRAdapter(ABC):
    """Abstract interface for speech-to-text transcription with word-level timestamps."""

    @abstractmethod
    def transcribe(
        self,
        audio_wav_path: Path,
        *,
        language: str = "vi",
    ) -> list[TranscriptSegment]:
        """Transcribe a 16 kHz mono WAV file into word-timestamped segments."""


class MockASR(BaseASRAdapter):
    """Offline deterministic ASR adapter for zero-cost testing and local pipelines."""

    def __init__(self, segments: Optional[Sequence[TranscriptSegment]] = None) -> None:
        self._scripted_segments: Optional[list[TranscriptSegment]] = (
            [seg.model_copy(deep=True) for seg in segments] if segments is not None else None
        )
        self.call_count: int = 0
        self.transcribed_paths: list[Path] = []

    def transcribe(
        self,
        audio_wav_path: Path,
        *,
        language: str = "vi",
    ) -> list[TranscriptSegment]:
        _ = language
        resolved = Path(audio_wav_path)
        if not resolved.is_file():
            raise FileNotFoundError(f"Audio WAV file does not exist: {resolved}")

        self.call_count += 1
        self.transcribed_paths.append(resolved)

        if self._scripted_segments is not None:
            prepared: list[TranscriptSegment] = []
            for seg in self._scripted_segments:
                seg_copy = seg.model_copy(deep=True)
                if not seg_copy.words and seg_copy.text.strip():
                    seg_copy.words = _synthesize_words_for_segment(
                        seg_copy.text,
                        seg_copy.start_sec,
                        seg_copy.end_sec,
                    )
                prepared.append(seg_copy)
            return prepared

        with wave.open(str(resolved), "rb") as wav_file:
            frame_rate = wav_file.getframerate() or 16000
            duration_sec = max(1.0, wav_file.getnframes() / float(frame_rate))

        templates: list[tuple[float, float, str]] = [
            (
                0.00,
                0.24,
                "Chúng ta cùng xét phương trình căn hai ích trừ một bằng ích trừ hai.",
            ),
            (
                0.28,
                0.46,
                "Theo các em điều kiện để vế phải không âm là gì?",
            ),
            (
                0.62,
                0.95,
                "Chính xác ta cần ích lớn hơn hoặc bằng hai trước khi bình phương hai vế.",
            ),
        ]

        generated: list[TranscriptSegment] = []
        for rel_start, rel_end, text in templates:
            start_t = round(duration_sec * rel_start, 3)
            end_t = round(max(start_t + 0.1, duration_sec * rel_end), 3)
            generated.append(
                TranscriptSegment(
                    start_sec=start_t,
                    end_sec=end_t,
                    text=text,
                    words=_synthesize_words_for_segment(text, start_t, end_t),
                    avg_logprob=-0.16,
                )
            )
        return generated


def load_wav_float32_mono_16k(path: Path) -> Any:
    """Read a Stage 0 WAV (PCM 16-bit, mono, 16 kHz) as float32 in [-1, 1].

    Raises ``ValueError`` for any other format instead of misreading it.
    """
    import numpy as np

    try:
        with wave.open(str(path), "rb") as wav_file:
            channels = wav_file.getnchannels()
            sample_width = wav_file.getsampwidth()
            rate = wav_file.getframerate()
            comp = wav_file.getcomptype()
            frames = wav_file.readframes(wav_file.getnframes())
    except (wave.Error, EOFError) as exc:
        raise ValueError(f"Cannot read WAV file {path}: {exc}") from exc

    if comp != "NONE" or sample_width != 2 or channels != 1 or rate != 16000:
        raise ValueError(
            f"Unsupported WAV format for ASR in {path}: got {channels} channel(s), "
            f"{sample_width * 8}-bit, {rate} Hz, compression {comp}; "
            "expected PCM 16-bit mono 16000 Hz."
        )
    return np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0


class FasterWhisperASRAdapter(BaseASRAdapter):
    """VRAM-aware ``faster-whisper`` adapter with lazy loading and guaranteed teardown.

    Configured via ``model_size`` and ``compute_type`` so low-VRAM GPUs (such as
    4 GB RTX 3050 Ti workstations) can run quantized models cleanly and release
    GPU memory immediately after Stage 1 finishes or errors.
    """

    def __init__(
        self,
        *,
        model_size: str = "small",
        compute_type: str = "int8_float16",
        device: str = "auto",
        beam_size: int = 5,
        vad_filter: bool = True,
        model_factory: Optional[Callable[..., Any]] = None,
        cuda_cache_clearer: Optional[Callable[[], None]] = None,
    ) -> None:
        if not model_size.strip():
            raise ValueError("model_size must be a non-empty string.")
        if not compute_type.strip():
            raise ValueError("compute_type must be a non-empty string.")

        self.model_size = model_size.strip()
        self.compute_type = compute_type.strip()
        self.device = device.strip() or "auto"
        self.beam_size = beam_size
        self.vad_filter = vad_filter
        self._model_factory = model_factory
        self._cuda_cache_clearer = cuda_cache_clearer
        self.cleanup_count: int = 0

    def _release_vram(self) -> None:
        """Force Python garbage collection and release CUDA cache if available."""
        self.cleanup_count += 1
        gc.collect()
        if self._cuda_cache_clearer is not None:
            self._cuda_cache_clearer()
            return

        torch_mod = sys.modules.get("torch")
        if torch_mod is None:
            try:
                import torch as torch_mod  # type: ignore[no-redef]
            except Exception:
                torch_mod = None

        if torch_mod is not None:
            try:
                if torch_mod.cuda.is_available():
                    torch_mod.cuda.empty_cache()
            except Exception:
                return

    def transcribe(
        self,
        audio_wav_path: Path,
        *,
        language: str = "vi",
    ) -> list[TranscriptSegment]:
        resolved = Path(audio_wav_path)
        if not resolved.is_file():
            raise FileNotFoundError(f"Audio WAV file does not exist: {resolved}")

        audio = load_wav_float32_mono_16k(resolved)

        model: Any = None
        try:
            if self._model_factory is not None:
                model = self._model_factory(
                    self.model_size,
                    device=self.device,
                    compute_type=self.compute_type,
                )
            else:
                from faster_whisper import WhisperModel

                model = WhisperModel(
                    self.model_size,
                    device=self.device,
                    compute_type=self.compute_type,
                )

            raw_segments, _info = model.transcribe(
                audio,
                language=language,
                beam_size=self.beam_size,
                vad_filter=self.vad_filter,
                condition_on_previous_text=False,
                word_timestamps=True,
            )

            segments: list[TranscriptSegment] = []
            for raw_seg in raw_segments:
                seg_start = max(0.0, float(raw_seg.start))
                seg_end = max(seg_start, float(raw_seg.end))
                raw_words = getattr(raw_seg, "words", None) or []
                words: list[TranscriptWord] = []
                for raw_word in raw_words:
                    w_text = str(getattr(raw_word, "word", "")).strip()
                    if not w_text:
                        continue
                    w_start = max(0.0, float(getattr(raw_word, "start", seg_start)))
                    w_end = max(w_start, float(getattr(raw_word, "end", w_start)))
                    w_prob = float(getattr(raw_word, "probability", 1.0))
                    words.append(
                        TranscriptWord(
                            word=w_text,
                            start_sec=round(w_start, 4),
                            end_sec=round(w_end, 4),
                            probability=min(1.0, max(0.0, w_prob)),
                        )
                    )

                segments.append(
                    TranscriptSegment(
                        start_sec=round(seg_start, 4),
                        end_sec=round(seg_end, 4),
                        text=str(raw_seg.text).strip(),
                        words=words,
                        avg_logprob=float(getattr(raw_seg, "avg_logprob", 0.0) or 0.0),
                    )
                )
            return segments
        finally:
            if model is not None:
                close_fn = getattr(model, "close", None)
                if callable(close_fn):
                    close_fn()
                del model
            self._release_vram()


def compute_prosody_stats(
    segments: Sequence[TranscriptSegment],
    *,
    turn_gap_sec: float = 0.6,
) -> ProsodyStats:
    """Compute WPM, post-question pause duration, and words-per-turn telemetry."""
    non_empty = [seg for seg in segments if seg.text.strip()]
    if not non_empty:
        return ProsodyStats(
            speaking_rate_wpm=0.0,
            post_question_pause_sec=0.0,
            turn_word_count=0.0,
        )

    ordered = sorted(non_empty, key=lambda seg: (seg.start_sec, seg.end_sec))

    turns: list[list[TranscriptSegment]] = [[ordered[0]]]
    for prev_seg, curr_seg in zip(ordered, ordered[1:]):
        gap = curr_seg.start_sec - prev_seg.end_sec
        if gap >= turn_gap_sec or _is_question_text(prev_seg.text):
            turns.append([curr_seg])
        else:
            turns[-1].append(curr_seg)

    turn_word_counts: list[int] = []
    phase_wpm_values: list[float] = []
    total_words = 0
    total_speech_duration = 0.0

    for turn_segments in turns:
        turn_words = sum(_count_spoken_words(seg.text) for seg in turn_segments)
        turn_duration = sum(max(0.0, seg.end_sec - seg.start_sec) for seg in turn_segments)
        turn_word_counts.append(turn_words)
        total_words += turn_words
        total_speech_duration += turn_duration
        if turn_duration > 0.0:
            phase_wpm_values.append(round((turn_words / turn_duration) * 60.0, 2))

    speaking_rate_wpm = (
        round((total_words / total_speech_duration) * 60.0, 2)
        if total_speech_duration > 0.0
        else 0.0
    )
    avg_turn_words = round(total_words / float(len(turn_word_counts)), 2)

    question_pauses: list[float] = []
    question_count = 0

    for idx, seg in enumerate(ordered):
        intra_question_found = False
        if len(seg.words) >= 2:
            for w_idx, word in enumerate(seg.words[:-1]):
                if _is_question_text(word.word):
                    question_count += 1
                    intra_question_found = True
                    pause = max(0.0, seg.words[w_idx + 1].start_sec - word.end_sec)
                    question_pauses.append(round(pause, 4))

        if _is_question_text(seg.text):
            question_count += 1
            if idx + 1 < len(ordered):
                pause = max(0.0, ordered[idx + 1].start_sec - seg.end_sec)
                question_pauses.append(round(pause, 4))
        elif not intra_question_found and seg.words and _is_question_text(seg.words[-1].word):
            question_count += 1
            if idx + 1 < len(ordered):
                pause = max(0.0, ordered[idx + 1].start_sec - seg.end_sec)
                question_pauses.append(round(pause, 4))

    avg_question_pause = (
        round(sum(question_pauses) / float(len(question_pauses)), 4)
        if question_pauses
        else 0.0
    )

    return ProsodyStats(
        speaking_rate_wpm=speaking_rate_wpm,
        post_question_pause_sec=avg_question_pause,
        turn_word_count=avg_turn_words,
        total_words=total_words,
        total_speech_duration_sec=round(total_speech_duration, 4),
        turn_count=len(turn_word_counts),
        question_count=question_count,
        phase_wpm_values=phase_wpm_values,
        turn_word_counts=turn_word_counts,
        post_question_pauses_sec=question_pauses,
    )


def build_asr_adapter(settings: DistillationSettings) -> BaseASRAdapter:
    """Instantiate the configured ASR adapter without eagerly loading model weights."""
    if settings.asr_provider == "mock":
        return MockASR()
    return FasterWhisperASRAdapter(
        model_size=settings.asr_model_size,
        compute_type=settings.asr_compute_type,
        device=settings.asr_device,
        beam_size=settings.asr_beam_size,
        vad_filter=settings.asr_vad_filter,
    )


class ASRProsodyStage(BasePipelineStage):
    """Stage 1 implementation: run ASR adapter and compute Vietnamese prosody metrics."""

    stage_name = "s1_asr_prosody"
    # Stage 1 depends strictly on extracted audio media, not on chat_replay or board ROI.
    upstream_stages = ()

    def __init__(
        self,
        asr_adapter: Optional[BaseASRAdapter] = None,
        settings: Optional[DistillationSettings] = None,
    ) -> None:
        self._asr_adapter = asr_adapter
        self._settings = settings

    def compute_input_hash(self, context: PipelineContext) -> str:
        """Fingerprint audio parameters, ASR model/compute settings, and prosody thresholds."""
        job = context.require_job()
        adapter = self._asr_adapter
        scripted_sig: Optional[list[dict[str, Any]]] = None
        if isinstance(adapter, MockASR) and adapter._scripted_segments is not None:
            scripted_sig = [seg.model_dump() for seg in adapter._scripted_segments]

        return hash_stage_inputs(
            {
                "stage": self.stage_name,
                "video_sha256": job.video_sha256,
                "audio_sample_rate": context.settings.audio_sample_rate,
                "audio_channels": context.settings.audio_channels,
                "asr_provider": context.settings.asr_provider,
                "asr_model_size": getattr(adapter, "model_size", context.settings.asr_model_size),
                "asr_compute_type": getattr(
                    adapter, "compute_type", context.settings.asr_compute_type
                ),
                "asr_device": getattr(adapter, "device", context.settings.asr_device),
                "asr_beam_size": getattr(adapter, "beam_size", context.settings.asr_beam_size),
                "asr_vad_filter": getattr(adapter, "vad_filter", context.settings.asr_vad_filter),
                "asr_language": context.settings.asr_language,
                "asr_condition_on_previous_text": False,
                "prosody_turn_gap_sec": context.settings.prosody_turn_gap_sec,
                "adapter_type": type(adapter).__qualname__ if adapter is not None else None,
                "scripted_segments": scripted_sig,
            }
        )

    def load_cached(self, artifact_path: Path) -> ASRStageOutput:
        """Load cached ``ASRStageOutput`` from JSON."""
        return ASRStageOutput.model_validate_json(artifact_path.read_text(encoding="utf-8"))

    def execute(self, context: PipelineContext) -> StageExecutionResult:
        """Transcribe the Stage 0 WAV file and calculate prosody telemetry."""
        job = context.require_job()
        ingest_artifact = context.artifacts.get("s0_ingest")
        if isinstance(ingest_artifact, IngestArtifact):
            audio_wav_path = Path(ingest_artifact.audio_wav_path)
        elif job.audio_wav_path:
            audio_wav_path = Path(job.audio_wav_path)
        else:
            raise RuntimeError("Stage 1 requires Stage 0 audio_wav_path.")

        adapter = self._asr_adapter or build_asr_adapter(context.settings)
        segments = adapter.transcribe(audio_wav_path, language=context.settings.asr_language)
        prosody = compute_prosody_stats(
            segments,
            turn_gap_sec=context.settings.prosody_turn_gap_sec,
        )

        output = ASRStageOutput(
            job_id=job.job_id,
            audio_wav_path=str(audio_wav_path.resolve()),
            segments=segments,
            prosody=prosody,
        )
        artifact_path = context.stage_artifact_path(self.stage_name)
        return StageExecutionResult(artifact=output, artifact_path=artifact_path)

    def run(
        self,
        *,
        job_id: str,
        audio_wav_path: Path | str,
        settings: Optional[DistillationSettings] = None,
    ) -> ASRStageOutput:
        """Standalone helper to run ASR + prosody without a full ``PipelineContext``."""
        effective_settings = settings or self._settings or DistillationSettings()
        adapter = self._asr_adapter or build_asr_adapter(effective_settings)
        wav_path = Path(audio_wav_path)
        segments = adapter.transcribe(wav_path, language=effective_settings.asr_language)
        prosody = compute_prosody_stats(
            segments,
            turn_gap_sec=effective_settings.prosody_turn_gap_sec,
        )
        return ASRStageOutput(
            job_id=job_id,
            audio_wav_path=str(wav_path.resolve()),
            segments=segments,
            prosody=prosody,
        )
