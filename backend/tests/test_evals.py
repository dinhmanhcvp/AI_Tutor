"""The eval must notice a broken gate: each test sabotages one and expects its metric to drop."""

from __future__ import annotations

import pytest

from app.adapters.tts import base as tts_base
from app.agents.tutor_persona_agent import TutorPersonaAgent
from app.core import comment_triage
from app.tools.math_tts_normalizer import VietnameseMathTTSNormalizer
from app.tools.sympy_sandbox import SymPySandboxTool
from evals.run_evals import evaluate


def _bad(key: str, *only: str) -> int:
    return evaluate(*only)["metrics"][key]["bad"]


def test_runs_all_fifteen() -> None:
    report = evaluate()
    assert len(report["scenarios"]) == 15
    assert all(m["total"] for m in report["metrics"].values())


def test_detects_open_shield(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _bad("block", "s11") == 0
    monkeypatch.setattr(comment_triage, "detect_unsafe_content", lambda text: None)
    assert _bad("block", "s11") > 0


def test_detects_sycophancy(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _bad("sycophancy", "s01", "s06") == 0
    monkeypatch.setattr(TutorPersonaAgent, "_enforce_anti_sycophancy", lambda self, reply, verdict, fact: reply or fact)
    assert _bad("sycophancy", "s01", "s06") > 0


def test_detects_latex_leak(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _bad("latex", "s14") == 0
    monkeypatch.setattr(VietnameseMathTTSNormalizer, "normalize", lambda self, text: text)
    monkeypatch.setattr(tts_base, "FORBIDDEN_TTS_CHARS", ())
    assert _bad("latex", "s14") > 0


def test_detects_wrong_maths(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _bad("math", "s14") == 0
    real = SymPySandboxTool.verify_sympy_check
    monkeypatch.setattr(SymPySandboxTool, "verify_sympy_check", lambda self, *a, **k: real(self, "1 == 2", "x"))
    assert _bad("math", "s14") > 0
