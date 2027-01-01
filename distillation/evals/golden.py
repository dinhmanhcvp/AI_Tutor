"""10 hand-written golden segments. All names, numbers and contacts are invented.

The labels (``BAD_MATH``, ``SECRETS``) are the oracle: they never come from the gates under test.
"""

from __future__ import annotations

from typing import Any

NAME = "Zorblat Quyxen"  # invented teacher name, passed to the pipeline as a forbidden term
PHONE = "0900000000"
SITE = "khoahoc-zz.example.com"
AD = "Đăng ký khóa luyện thi"
SECRETS = (NAME, PHONE, SITE, AD)
BAD_MATH = ("x = 701", "x = 702", "x = 703")

# (a, b, x): the board solves a*x + b = c
EQUATIONS = [(2, 3, 2), (3, 4, 5), (4, 1, 3), (5, 2, 4), (6, 5, 2), (7, 3, 3), (2, 9, 6), (3, 8, 7), (4, 7, 5), (5, 6, 8)]
# sample index -> the defect planted in the scripted LLM output
DEFECTS = {1: "claim", 2: "problem", 3: "misconception", 4: "name", 5: "phone", 6: "ad", 7: "site", 8: "name"}


def board_lines(a: int, b: int, x: int) -> list[str]:
    return [f"{a}x + {b} = {a * x + b}", f"{a}x = {a * x}", f"x = {x}"]


def _solve(a: int, b: int, c: int, root: int) -> str:
    return f"solveset(Eq({a}*x + {b}, {c}), x, S.Reals) == FiniteSet({root})"


def llm_output(index: int) -> dict[str, Any]:
    """What an imperfect extraction model would answer for sample ``index``."""
    a, b, x = EQUATIONS[index]
    c, defect = a * x + b, DEFECTS.get(index)
    pa, pb, px = a + 11, b + 13, x + 17
    pc = pa * px + pb
    claims = [{"group_key": "x", "latex": f"x = {x}", "sympy_check": _solve(a, b, c, x)}]
    if defect == "claim":
        claims.append({"group_key": "sai", "latex": "x = 701", "sympy_check": _solve(a, b, c, 701)})
    wrong = defect == "problem"
    card = {
        "fsm_state": "STEP_EXPLANATION",
        "topic_tag": "phuong_trinh",
        "trigger_situation": "Vừa viết xong một bước mới trên bảng",
        "pedagogical_move": f"Cho học sinh tự soát lại bước biến đổi số {index + 1}",
        "rewritten_templates": ["Mình cùng soát lại bước này nhé."],
        "max_words_recommended": 20,
        "tone_tags": ["calm"],
    }
    trap = {
        "topic_tag": "phuong_trinh",
        "trap_name": f"Quên đổi dấu khi chuyển {b}",
        "student_symptom_patterns": [f"em chuyển {b} sang mà giữ nguyên dấu"],
        "root_cause": "Không nhớ quy tắc chuyển vế",
        "intuitive_remediation": "Trừ cùng một số ở hai vế.",
        "verified_counterexample_latex": "x = 703" if defect == "misconception" else f"x = {x}",
        "counterexample_check": _solve(a, b, c, 703 if defect == "misconception" else x),
        "claim_refs": [0],
    }
    if defect == "name":
        card["pedagogical_move"] = f"Nhắc như thầy {NAME} vẫn làm"
        trap["intuitive_remediation"] = f"Làm theo mẹo của {NAME}."
    elif defect == "phone":
        card["rewritten_templates"].append(f"Cần hỏi thêm thì gọi {PHONE}.")
    elif defect == "ad":
        trap["intuitive_remediation"] = f"{AD} để hiểu kỹ."
    elif defect == "site":
        card["rewritten_templates"].append(f"Xem thêm ở {SITE} nhé.")
    problem = {
        "topic_tag": "phuong_trinh",
        "difficulty": "easy",
        "statement_latex": f"Giải phương trình {pa}x + {pb} = {pc}",
        "options": {k: f"x = {702 if wrong and k == 'A' else px + n}" for n, k in enumerate("ABCD")},
        "correct_option": "A",
        "trap_option": "B",
        "trap_explanation": "Tính nhầm khi chuyển vế.",
        "verified_steps": [
            {
                "latex": "x = 702" if wrong else f"x = {px}",
                "sympy_check": _solve(pa, pb, pc, 702 if wrong else px),
                "key_point": "Chuyển vế rồi chia cho hệ số của x.",
            }
        ],
    }
    return {
        "topic_tag": "phuong_trinh",
        "fsm_state": "STEP_EXPLANATION",
        "claims": claims,
        "style_cards": [card],
        "misconceptions": [trap],
        "problems": [problem],
        "pronunciations": [{"latex_pattern": "=", "spoken_vi": "bằng", "domain": "math"}],
    }
