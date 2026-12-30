"""Shared pytest fixtures for AI Livestream Tutor Phase 1 test suite."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Generator

import pytest

from app.schemas.problem import ProblemBank
from app.tools.sympy_sandbox import SymPySandboxTool

BACKEND_DIR = Path(__file__).resolve().parents[1]
SAMPLE_BANK_PATH = BACKEND_DIR / "data" / "problem_bank_sample.json"


@pytest.fixture(scope="module")
def sympy_sandbox() -> Generator[SymPySandboxTool, None, None]:
    sandbox = SymPySandboxTool(timeout_sec=2.0)
    yield sandbox
    sandbox.close()


@pytest.fixture(scope="module")
def sample_problem_bank() -> ProblemBank:
    raw = json.loads(SAMPLE_BANK_PATH.read_text(encoding="utf-8"))
    return ProblemBank.model_validate(raw)
