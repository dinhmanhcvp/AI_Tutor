"""Deterministic rule-based mock LLM handler for Stage 3 deictic resolution."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any, Optional

from distillation.adapters.llm.mock_llm import MockHandler, MockLLMAdapter

_OUTER_DOLLAR_RE = re.compile(r"\A\$\$?([\s\S]+?)\$\$?\Z")
_OUTER_PAREN_MATH_RE = re.compile(r"\A\\(?:\(([\s\S]+?)\\\)|\[([\s\S]+?)\\\])\Z")
_CONDITION_OP_RE = re.compile(
    r"\\(?:ge|geq|le|leq|neq|ne)\b|>=|<=|!=|[<>≥≤≠]"
)

_RADICAND_DEICTIC_RE = re.compile(
    r"\b(?:cụm|biểu\s+thức|cái|phần|lượng)\s+(?:ở\s+)?(?:trong|dưới\s+dấu)\s+căn(?:\s+(?:này|đó|kia))?\b",
    re.IGNORECASE,
)
_NUMERATOR_DEICTIC_RE = re.compile(
    r"\b(?:(?:cụm|biểu\s+thức|phần)\s+(?:ở\s+)?trên\s+tử(?:\s+số)?(?:\s+(?:này|đó))?|tử\s+số\s+(?:này|đó))\b",
    re.IGNORECASE,
)
_DENOMINATOR_DEICTIC_RE = re.compile(
    r"\b(?:(?:cụm|biểu\s+thức|phần)\s+(?:ở\s+)?dưới\s+mẫu(?:\s+số)?(?:\s+(?:này|đó))?|mẫu\s+số\s+(?:này|đó))\b",
    re.IGNORECASE,
)
_LHS_DEICTIC_RE = re.compile(r"\b(?:vế|bên)\s+trái\s+(?:này|đó)\b", re.IGNORECASE)
_RHS_DEICTIC_RE = re.compile(r"\b(?:vế|bên)\s+phải\s+(?:này|đó)\b", re.IGNORECASE)
_COND_NOUN_DEICTIC_RE = re.compile(
    r"\b(bất\s+phương\s+trình|điều\s+kiện)\s+(?:này|đó|kia|vừa\s+viết|mới\s+viết|ở\s+trên|trên)\b",
    re.IGNORECASE,
)
_EQ_NOUN_DEICTIC_RE = re.compile(
    r"\b(phương\s+trình|hệ\s+thức|đẳng\s+thức)\s+(?:này|đó|kia|vừa\s+viết|mới\s+viết|dưới\s+đây)\b",
    re.IGNORECASE,
)
_UPPER_NOUN_DEICTIC_RE = re.compile(
    r"\b(phương\s+trình|hệ\s+thức|đẳng\s+thức|biểu\s+thức|công\s+thức|dòng|bước)\s+(?:ở\s+)?trên(?:\s+bảng)?\b",
    re.IGNORECASE,
)
_EXPR_NOUN_DEICTIC_RE = re.compile(
    r"\b(biểu\s+thức|công\s+thức|dòng|bước|hàm\s+số|đa\s+thức|tích|tổng|thương)\s+(?:này|đó|kia|vừa\s+viết|mới\s+viết|dưới\s+đây)\b",
    re.IGNORECASE,
)
_GENERIC_THIS_RE = re.compile(
    r"\b(?:thằng|cái|anh|cụm|chỗ|số\s+hạng|lượng|ông)\s+(?:này|đó|kia)\b",
    re.IGNORECASE,
)
_GENERIC_UPPER_RE = re.compile(
    r"\b(?:cụm|cái|thằng)\s+(?:ở\s+)?trên\b",
    re.IGNORECASE,
)
_SUBSTITUTE_HERE_RE = re.compile(
    r"\b(thay|thế|lắp)\s+vào\s+đây\b",
    re.IGNORECASE,
)
_MOVE_THERE_RE = re.compile(
    r"\bsang\s+(?:đây|kia|bên\s+kia|vế\s+kia)\b",
    re.IGNORECASE,
)


def _strip_math_delimiters(expr: str) -> str:
    """Strip outer LaTeX math delimiters from a board formula line."""
    cleaned = expr.strip()
    m_dollar = _OUTER_DOLLAR_RE.fullmatch(cleaned)
    if m_dollar is not None:
        return m_dollar.group(1).strip()
    m_paren = _OUTER_PAREN_MATH_RE.fullmatch(cleaned)
    if m_paren is not None:
        inner = m_paren.group(1) if m_paren.group(1) is not None else m_paren.group(2)
        return (inner or "").strip()
    return cleaned


def _collect_board_lines(data: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Extract normalized non-empty ``(all_lines, new_lines)`` from task ``data``."""
    raw_new = data.get("newly_written_latex") or []
    new_lines = [
        _strip_math_delimiters(str(item))
        for item in raw_new
        if str(item).strip() and _strip_math_delimiters(str(item))
    ]

    raw_board = data.get("board_latex_lines") or []
    all_lines = [
        _strip_math_delimiters(str(item))
        for item in raw_board
        if str(item).strip() and _strip_math_delimiters(str(item))
    ]

    full_board = str(data.get("full_board_latex") or "").strip()
    if not all_lines and full_board:
        all_lines = [
            _strip_math_delimiters(line)
            for line in full_board.splitlines()
            if line.strip() and _strip_math_delimiters(line)
        ]

    if not all_lines and new_lines:
        all_lines = list(new_lines)

    return all_lines, new_lines


def _extract_balanced_braces(text: str, open_idx: int) -> Optional[tuple[str, int]]:
    """Return ``(content, next_index)`` for a ``{...}`` group starting at ``open_idx``."""
    if open_idx >= len(text) or text[open_idx] != "{":
        return None
    depth = 0
    cursor = open_idx
    while cursor < len(text):
        ch = text[cursor]
        if ch == "\\" and cursor + 1 < len(text):
            cursor += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[open_idx + 1 : cursor], cursor + 1
        cursor += 1
    return None


def _find_command_args(
    lines: list[str],
    command_names: tuple[str, ...],
    arity: int = 1,
) -> Optional[tuple[str, ...]]:
    """Find the most recent LaTeX command among ``command_names`` and extract its brace arguments."""
    pattern = re.compile(r"\\(?:" + "|".join(re.escape(name) for name in command_names) + r")(?![A-Za-z])")
    for line in reversed(lines):
        matches = list(pattern.finditer(line))
        for match in reversed(matches):
            pos = match.end()
            while pos < len(line) and line[pos].isspace():
                pos += 1
            # Skip optional bracket argument such as \sqrt[3]{...}
            if pos < len(line) and line[pos] == "[":
                close_bracket = line.find("]", pos + 1)
                if close_bracket == -1:
                    continue
                pos = close_bracket + 1
                while pos < len(line) and line[pos].isspace():
                    pos += 1

            extracted: list[str] = []
            ok = True
            for _ in range(arity):
                while pos < len(line) and line[pos].isspace():
                    pos += 1
                parsed = _extract_balanced_braces(line, pos)
                if parsed is None or not parsed[0].strip():
                    ok = False
                    break
                extracted.append(parsed[0].strip())
                pos = parsed[1]
            if ok and len(extracted) == arity:
                return tuple(extracted)
    return None


def _split_top_level_equation(expr: str) -> Optional[tuple[str, str]]:
    """Split a single top-level equality ``LHS = RHS`` while ignoring ``<=``, ``>=``, ``!=``."""
    depth = 0
    for idx, ch in enumerate(expr):
        if ch in "{([":
            depth += 1
        elif ch in "})]":
            depth = max(0, depth - 1)
        elif ch == "=" and depth == 0:
            prev_ch = expr[idx - 1] if idx > 0 else ""
            next_ch = expr[idx + 1] if idx + 1 < len(expr) else ""
            if prev_ch in ("<", ">", "!", "=") or next_ch in ("=", ">"):
                continue
            lhs = expr[:idx].strip()
            rhs = expr[idx + 1 :].strip()
            if lhs and rhs:
                return lhs, rhs
    return None


def resolve_deictic(data: dict[str, Any]) -> dict[str, str]:
    """Deterministically resolve Vietnamese deictic references against provided board LaTeX."""
    spoken = str(
        data.get("raw_spoken_text")
        or data.get("transcript_text")
        or data.get("spoken_text")
        or ""
    ).strip()
    if not spoken:
        return {"resolved_text": ""}

    all_lines, new_lines = _collect_board_lines(data)
    if not all_lines and not new_lines:
        return {"resolved_text": spoken}

    focus_expr = new_lines[-1] if new_lines else all_lines[-1]
    if len(all_lines) >= 2 and all_lines[-1] == focus_expr:
        upper_expr = all_lines[-2]
    elif all_lines:
        upper_expr = all_lines[0]
    else:
        upper_expr = focus_expr

    prioritized_lines = list(all_lines)
    for line in new_lines:
        if line not in prioritized_lines:
            prioritized_lines.append(line)

    eq_candidates = [ln for ln in new_lines if _split_top_level_equation(ln) is not None]
    if not eq_candidates:
        eq_candidates = [ln for ln in prioritized_lines if _split_top_level_equation(ln) is not None]
    eq_expr = eq_candidates[-1] if eq_candidates else focus_expr
    eq_parts = _split_top_level_equation(eq_expr)
    lhs_expr = eq_parts[0] if eq_parts is not None else None
    rhs_expr = eq_parts[1] if eq_parts is not None else None

    cond_candidates = [ln for ln in (new_lines or prioritized_lines) if _CONDITION_OP_RE.search(ln)]
    if not cond_candidates:
        cond_candidates = [ln for ln in prioritized_lines if _CONDITION_OP_RE.search(ln)]
    cond_expr = cond_candidates[-1] if cond_candidates else None

    radicand_tuple = _find_command_args(new_lines, ("sqrt",), 1) or _find_command_args(
        prioritized_lines, ("sqrt",), 1
    )
    radicand_expr = radicand_tuple[0] if radicand_tuple is not None else None

    frac_tuple = _find_command_args(
        new_lines, ("frac", "dfrac", "tfrac"), 2
    ) or _find_command_args(prioritized_lines, ("frac", "dfrac", "tfrac"), 2)
    frac_num = frac_tuple[0] if frac_tuple is not None else None
    frac_den = frac_tuple[1] if frac_tuple is not None else None

    slots: list[str] = []

    def _stash(replacement: str) -> str:
        token = f"\x00SLOT_{len(slots)}\x00"
        slots.append(replacement)
        return token

    def _apply(pattern: re.Pattern[str], builder: Callable[[re.Match[str]], str], text: str) -> str:
        return pattern.sub(lambda m: _stash(builder(m)), text)

    working = spoken

    if radicand_expr is not None:
        working = _apply(
            _RADICAND_DEICTIC_RE,
            lambda _m: f"biểu thức trong căn ${radicand_expr}$",
            working,
        )
    if frac_num is not None:
        working = _apply(
            _NUMERATOR_DEICTIC_RE,
            lambda _m: f"tử số ${frac_num}$",
            working,
        )
    if frac_den is not None:
        working = _apply(
            _DENOMINATOR_DEICTIC_RE,
            lambda _m: f"mẫu số ${frac_den}$",
            working,
        )
    if lhs_expr is not None:
        working = _apply(
            _LHS_DEICTIC_RE,
            lambda _m: f"vế trái ${lhs_expr}$",
            working,
        )
    if rhs_expr is not None:
        working = _apply(
            _RHS_DEICTIC_RE,
            lambda _m: f"vế phải ${rhs_expr}$",
            working,
        )

    cond_target = cond_expr or radicand_expr or focus_expr
    working = _apply(
        _COND_NOUN_DEICTIC_RE,
        lambda m: f"{m.group(1)} ${cond_target}$",
        working,
    )
    working = _apply(
        _EQ_NOUN_DEICTIC_RE,
        lambda m: f"{m.group(1)} ${eq_expr}$",
        working,
    )
    working = _apply(
        _UPPER_NOUN_DEICTIC_RE,
        lambda m: f"{m.group(1)} ${upper_expr}$",
        working,
    )
    working = _apply(
        _EXPR_NOUN_DEICTIC_RE,
        lambda m: f"{m.group(1)} ${focus_expr}$",
        working,
    )

    has_move_phrase = bool(_MOVE_THERE_RE.search(working))
    generic_target = lhs_expr if (has_move_phrase and lhs_expr is not None) else focus_expr
    working = _apply(
        _GENERIC_THIS_RE,
        lambda _m: f"biểu thức ${generic_target}$",
        working,
    )
    working = _apply(
        _GENERIC_UPPER_RE,
        lambda _m: f"biểu thức ${upper_expr}$",
        working,
    )
    working = _apply(
        _SUBSTITUTE_HERE_RE,
        lambda m: f"{m.group(1)} vào ${eq_expr}$",
        working,
    )
    move_target = rhs_expr if rhs_expr is not None else eq_expr
    working = _apply(
        _MOVE_THERE_RE,
        lambda _m: f"sang vế ${move_target}$",
        working,
    )

    for idx, val in enumerate(slots):
        working = working.replace(f"\x00SLOT_{idx}\x00", val)

    return {"resolved_text": working}


HANDLERS: dict[str, MockHandler] = {
    "resolve_deictic": resolve_deictic,
}


def build_mock_align_adapter() -> MockLLMAdapter:
    """Instantiate ``MockLLMAdapter`` pre-registered with Stage 3 ``HANDLERS``."""
    return MockLLMAdapter(HANDLERS)
