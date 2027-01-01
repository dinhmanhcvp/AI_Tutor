"""Build a ready-to-run `StreamHarness` from settings, wiring the distilled knowledge store."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from app.adapters.chat.base import BaseChatAdapter
from app.adapters.llm.base import BaseLLMAdapter
from app.adapters.stage.base import BaseStageSink
from app.adapters.tts.base import BaseTTSAdapter
from app.agents.tutor_persona_agent import TutorPersonaAgent
from app.agents.verifier_agent import VerifierAgent
from app.config import AppSettings
from app.core.audio_choreographer import AudioChoreographer
from app.core.clock import Clock
from app.core.comment_triage import CommentTriageEngine
from app.core.state_machine import TransitionRecord
from app.core.stream_harness import StreamHarness
from app.schemas.comment import RawChatComment, TriageClassification
from app.schemas.problem import PreVerifiedProblem
from app.tools.distilled_knowledge import LEXICON_FILE, MisconceptionLookup, StyleRetriever
from app.tools.math_tts_normalizer import VietnameseMathTTSNormalizer, load_distilled_lexicon
from app.tools.sympy_sandbox import SymPySandboxTool

logger = logging.getLogger(__name__)


def _load_knowledge(data_dir: Path, tts: BaseTTSAdapter) -> tuple[Optional[StyleRetriever], Optional[MisconceptionLookup]]:
    """Every problem with the store degrades to "not wired" and is reported in a single warning."""
    if not data_dir.is_dir():
        logger.warning("Distilled knowledge not loaded: %s is not a directory", data_dir)
        return None, None
    problems: list[str] = []

    style: Optional[StyleRetriever] = None
    if (data_dir / "chroma_style_db").is_dir():
        style = StyleRetriever(data_dir)

    lookup: Optional[MisconceptionLookup] = MisconceptionLookup(data_dir, warn=False)
    problems.extend(e for e in lookup.load_errors if (data_dir / e.split(" ")[0]).exists())
    if not len(lookup):
        lookup = None

    rules = 0
    lexicon = data_dir / LEXICON_FILE
    if lexicon.exists():
        try:
            json.loads(lexicon.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            problems.append(f"{LEXICON_FILE} ({type(exc).__name__})")
        else:
            # The adapter's own normalizer, so the shared module default is never mutated.
            normalizer = tts._normalizer or VietnameseMathTTSNormalizer()
            rules = load_distilled_lexicon(lexicon, normalizer)
            tts._normalizer = normalizer

    if problems:
        logger.warning("Distilled knowledge partly unreadable in %s: %s", data_dir, ", ".join(problems))
    elif style is None and lookup is None and not rules:
        logger.warning("Distilled knowledge not loaded: no usable asset in %s", data_dir)
    return style, lookup


def build_harness(
    settings: AppSettings,
    problems: Sequence[PreVerifiedProblem],
    clock: Clock,
    chat: BaseChatAdapter,
    tts: BaseTTSAdapter,
    stage: BaseStageSink,
    llm: BaseLLMAdapter,
    *,
    sqlite_db_path: Path | str | None = None,
    poll_duration_sec: Optional[int] = None,
    triage_interval_sec: Optional[float] = None,
    allow_off_topic_solve: bool = False,
    session_id: Optional[str] = None,
    on_state_change: Optional[Callable[[TransitionRecord], Any]] = None,
    on_comment_triaged: Optional[Callable[[RawChatComment, TriageClassification], None]] = None,
) -> StreamHarness:
    """The caller closes `harness.triage_engine` and `harness.verifier_agent.sandbox`."""
    if settings.stream_mode == "POMODORO_STUDY":
        raise NotImplementedError("stream_mode POMODORO_STUDY is not implemented yet")
    style, lookup = _load_knowledge(Path(settings.distilled_data_dir), tts)
    triage = CommentTriageEngine(
        sqlite_db_path=sqlite_db_path if sqlite_db_path is not None else settings.sqlite_db_path,
        llm_adapter=llm,
        cluster_window_sec=settings.cluster_window_sec,
        clock=clock,
    )
    verifier = VerifierAgent(
        sandbox=SymPySandboxTool(timeout_sec=settings.sympy_timeout_sec),
        clock=clock,
        triage_engine=triage,
        misconception_lookup=lookup,
    )
    return StreamHarness(
        problems=problems,
        clock=clock,
        chat_adapter=chat,
        tts_adapter=tts,
        stage_sink=stage,
        triage_engine=triage,
        verifier_agent=verifier,
        tutor_agent=TutorPersonaAgent(llm_adapter=llm, style_retriever=style, clock=clock),
        choreographer=AudioChoreographer(
            clock=clock, tts_adapter=tts, stage_sink=stage, prebuffer_size=settings.prebuffer_size
        ),
        poll_duration_sec=poll_duration_sec if poll_duration_sec is not None else settings.poll_duration_sec,
        triage_interval_sec=triage_interval_sec if triage_interval_sec is not None else settings.triage_interval_sec,
        mentor_approval_required=settings.mentor_approval_required,
        allow_off_topic_solve=allow_off_topic_solve,
        stream_mode=settings.stream_mode,
        session_id=session_id,
        on_state_change=on_state_change,
        on_comment_triaged=on_comment_triaged,
    )
