"""Single import point for backend code reused by the distillation pipeline."""

from __future__ import annotations

import sys

from distillation.config import PROJECT_ROOT

_BACKEND_DIR = str(PROJECT_ROOT / "backend")
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from app.schemas.problem import PreVerifiedProblem, VerifiedStep  # noqa: E402
from app.tools.sympy_sandbox import SymPySandboxTool, get_default_sandbox  # noqa: E402

__all__ = ["PreVerifiedProblem", "SymPySandboxTool", "VerifiedStep", "get_default_sandbox"]
