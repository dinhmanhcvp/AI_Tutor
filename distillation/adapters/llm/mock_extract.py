"""Offline handler for ``extract_pedagogy``: every output is derived from the input data."""

from __future__ import annotations

import re
from typing import Any

# latex fragment -> how it is read aloud
_READINGS = {r"\sqrt": "căn", "^2": "bình phương", r"\frac": "phần", r"\ge": "lớn hơn hoặc bằng", "=": "bằng"}
_LINEAR = re.compile(r"\s*(\d+)x\s*\+\s*(\d+)\s*=\s*(\d+)\s*")


def _problem(topic: str, a: int, b: int) -> dict[str, Any]:
    a, b = a + 1, b + 1
    root = a + b
    total = a * root + b
    return {
        "topic_tag": topic,
        "difficulty": "easy",
        "statement_latex": f"Giải phương trình {a}x + {b} = {total}",
        "options": {k: f"x = {root + n}" for n, k in enumerate("ABCD")},
        "correct_option": "A",
        "trap_option": "B",
        "trap_explanation": "Tính nhầm khi chuyển vế.",
        "verified_steps": [
            {
                "latex": f"x = {root}",
                "sympy_check": f"solveset(Eq({a}*x + {b}, {total}), x, S.Reals) == FiniteSet({root})",
                "key_point": "Chuyển vế rồi chia cho hệ số của x.",
            }
        ],
    }


def extract_pedagogy(data: dict[str, Any]) -> dict[str, Any]:
    lines = data.get("newly_written_latex") or []
    speech = (data.get("raw_spoken_text") or "").casefold()
    topic = data.get("subject") or "general"
    out: dict[str, Any] = {
        "topic_tag": topic,
        "fsm_state": "STEP_EXPLANATION",
        "claims": [
            {"group_key": line.split("=")[0].strip() or line, "latex": line, "sympy_check": ""}
            for line in lines
            if "=" in line
        ],
        "style_cards": [],
        "misconceptions": [],
        "pronunciations": [
            {"latex_pattern": pattern, "spoken_vi": reading, "domain": "math", "example_context": line}
            for line in lines
            for pattern, reading in _READINGS.items()
            if pattern in line and reading in speech
        ],
        "problems": [_problem(topic, int(m[1]), int(m[2])) for line in lines if (m := _LINEAR.fullmatch(line))],
    }
    if speech.strip():
        out["style_cards"].append(
            {
                "fsm_state": "STEP_EXPLANATION",
                "topic_tag": topic,
                "trigger_situation": "Vừa viết xong một bước mới trên bảng",
                "pedagogical_move": "Dừng lại để học sinh tự kiểm tra bước vừa viết",
                "rewritten_templates": ["Mình cùng soát lại bước này nhé."],
                "max_words_recommended": 20,
                "tone_tags": ["calm"],
            }
        )
    if lines and any(cue in speech for cue in ("nhầm", "lưu ý", "cẩn thận")):
        out["misconceptions"].append(
            {
                "topic_tag": topic,
                "trap_name": f"Dễ nhầm ở bước {lines[0]}",
                "root_cause": "Bỏ qua điều kiện của bước biến đổi",
                "intuitive_remediation": "Kiểm tra điều kiện trước khi biến đổi.",
                "claim_refs": [0] if out["claims"] else [],
            }
        )
    return out


HANDLERS = {"extract_pedagogy": extract_pedagogy}
