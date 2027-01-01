"""LaTeX and scientific notation normalizer for natural Vietnamese TTS speech.

Rule #3 Enforcement (Zero Raw LaTeX in Speech):
Guarantees that no raw LaTeX tokens (`$`, `\\`, `^`, `{`, `}`, `_`) ever reach any TTS engine,
while rendering mathematical and physics expressions in idiomatic spoken Vietnamese.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable, Optional

FORBIDDEN_LATEX_CHARS: tuple[str, ...] = ("$", "\\", "^", "{", "}")

_DIGITS_VI: tuple[str, ...] = (
    "không",
    "một",
    "hai",
    "ba",
    "bốn",
    "năm",
    "sáu",
    "bảy",
    "tám",
    "chín",
)


def int_to_vietnamese(n: int) -> str:
    """Convert a non-negative integer into natural spoken Vietnamese."""
    if n < 0:
        return "âm " + int_to_vietnamese(-n)
    if n < 10:
        return _DIGITS_VI[n]
    if n < 100:
        tens, ones = divmod(n, 10)
        if tens == 1:
            if ones == 0:
                return "mười"
            if ones == 5:
                return "mười lăm"
            return f"mười {_DIGITS_VI[ones]}"
        prefix = f"{_DIGITS_VI[tens]} mươi"
        if ones == 0:
            return prefix
        if ones == 1:
            return f"{prefix} mốt"
        if ones == 5:
            return f"{prefix} lăm"
        return f"{prefix} {_DIGITS_VI[ones]}"
    if n < 1000:
        hundreds, rem = divmod(n, 100)
        prefix = f"{_DIGITS_VI[hundreds]} trăm"
        if rem == 0:
            return prefix
        if rem < 10:
            return f"{prefix} linh {_DIGITS_VI[rem]}"
        return f"{prefix} {int_to_vietnamese(rem)}"
    if n < 1_000_000:
        thousands, rem = divmod(n, 1000)
        prefix = f"{int_to_vietnamese(thousands)} nghìn"
        if rem == 0:
            return prefix
        if rem < 10:
            return f"{prefix} không trăm linh {_DIGITS_VI[rem]}"
        if rem < 100:
            return f"{prefix} không trăm {int_to_vietnamese(rem)}"
        return f"{prefix} {int_to_vietnamese(rem)}"
    if n < 1_000_000_000:
        millions, rem = divmod(n, 1_000_000)
        prefix = f"{int_to_vietnamese(millions)} triệu"
        if rem == 0:
            return prefix
        return f"{prefix} {int_to_vietnamese(rem)}"
    return " ".join(_DIGITS_VI[int(ch)] for ch in str(n))


def number_str_to_vietnamese(raw: str) -> str:
    """Convert an integer or decimal string (e.g. '12', '3.14') into Vietnamese words."""
    cleaned = raw.strip().replace(",", ".")
    if "." in cleaned:
        int_part, dec_part = cleaned.split(".", 1)
        left = int_to_vietnamese(int(int_part)) if int_part else "không"
        right_digits = (
            int_to_vietnamese(int(dec_part))
            if len(dec_part) <= 2 and not dec_part.startswith("0")
            else " ".join(_DIGITS_VI[int(c)] for c in dec_part if c.isdigit())
        )
        return f"{left} phẩy {right_digits}"
    return int_to_vietnamese(int(cleaned))


def _extract_braced(text: str, start_idx: int) -> tuple[str, int] | None:
    """Extract content of `{...}` starting at `start_idx` (skipping leading spaces).

    Returns (inner_content, next_index_after_closing_brace) or None if not braced.
    """
    idx = start_idx
    while idx < len(text) and text[idx].isspace():
        idx += 1
    if idx >= len(text) or text[idx] != "{":
        return None
    depth = 0
    content_start = idx + 1
    i = idx
    while i < len(text):
        ch = text[i]
        if ch == "\\" and i + 1 < len(text) and text[i + 1] in ("{", "}"):
            # Escaped set braces \{ or \} do not affect LaTeX argument grouping depth
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[content_start:i], i + 1
        i += 1
    # Unclosed brace fallback: consume to end
    return text[content_start:], len(text)


def _extract_bracketed(text: str, start_idx: int) -> tuple[str, int] | None:
    """Extract optional `[...]` argument starting at `start_idx`."""
    idx = start_idx
    while idx < len(text) and text[idx].isspace():
        idx += 1
    if idx >= len(text) or text[idx] != "[":
        return None
    depth = 0
    content_start = idx + 1
    for i in range(idx, len(text)):
        if text[i] == "[":
            depth += 1
        elif text[i] == "]":
            depth -= 1
            if depth == 0:
                return text[content_start:i], i + 1
    return None


_TEXT_ABBREVIATIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bĐKXĐ\b"), "điều kiện xác định"),
    (re.compile(r"\bĐK\b"), "điều kiện"),
    (re.compile(r"\bTH1\b"), "trường hợp một"),
    (re.compile(r"\bTH2\b"), "trường hợp hai"),
    (re.compile(r"\bTH3\b"), "trường hợp ba"),
    (re.compile(r"\bBPT\b"), "bất phương trình"),
    (re.compile(r"\bPT\b"), "phương trình"),
    (re.compile(r"\bVP\b"), "vế phải"),
    (re.compile(r"\bVT\b"), "vế trái"),
    (re.compile(r"\bA/B/C/D\b"), "A, B, C hoặc D"),
)

_LENGTH_UNITS: dict[str, str] = {
    "km": "ki lô mét",
    "m": "mét",
    "dm": "đề xi mét",
    "cm": "xăng ti mét",
    "mm": "mi li mét",
}

# Canonical unit dictionary for `\text{...}` / `\mathrm{...}` (and unambiguous number+unit forms).
_TEXT_UNIT_EXACT: dict[str, str] = {
    "km/h": "ki lô mét trên giờ",
    "m/s": "mét trên giây",
    "cm/s": "xăng ti mét trên giây",
    "mm/s": "mi li mét trên giây",
    "m/s^2": "mét trên giây bình phương",
    "cm/s^2": "xăng ti mét trên giây bình phương",
    "mm/s^2": "mi li mét trên giây bình phương",
    "kg/m^3": "ki lô gam trên mét khối",
    "g/cm^3": "gam trên xăng ti mét khối",
    "N/m": "niu tơn trên mét",
    "N/m^2": "niu tơn trên mét vuông",
    "N/m^3": "niu tơn trên mét khối",
    "V/m": "vôn trên mét",
    "W/m^2": "oát trên mét vuông",
    "rad/s": "ra đi an trên giây",
    "rad/s^2": "ra đi an trên giây bình phương",
    "mol/l": "mon trên lít",
    "mol/L": "mon trên lít",
    "J/kg.K": "jun trên ki lô gam ken vin",
    "N.m": "niu tơn mét",
    "N": "niu tơn",
    "kN": "ki lô niu tơn",
    "mN": "mi li niu tơn",
    "J": "jun",
    "kJ": "ki lô jun",
    "MJ": "mê ga jun",
    "mJ": "mi li jun",
    "W": "oát",
    "kW": "ki lô oát",
    "MW": "mê ga oát",
    "mW": "mi li oát",
    "Wh": "oát giờ",
    "kWh": "ki lô oát giờ",
    "V": "vôn",
    "kV": "ki lô vôn",
    "mV": "mi li vôn",
    "mA": "mi li am pe",
    "kA": "ki lô am pe",
    "Pa": "pát can",
    "kPa": "ki lô pát can",
    "MPa": "mê ga pát can",
    "atm": "át mốt phe",
    "mmHg": "mi li mét thủy ngân",
    "Hz": "héc",
    "kHz": "ki lô héc",
    "MHz": "mê ga héc",
    "GHz": "gi ga héc",
    "kg": "ki lô gam",
    "g": "gam",
    "mg": "mi li gam",
    "km": "ki lô mét",
    "m": "mét",
    "dm": "đề xi mét",
    "cm": "xăng ti mét",
    "mm": "mi li mét",
    "nm": "na nô mét",
    "s": "giây",
    "ms": "mi li giây",
    "min": "phút",
    "h": "giờ",
    "l": "lít",
    "L": "lít",
    "ml": "mi li lít",
    "mL": "mi li lít",
    "mol": "mon",
    "rad": "ra đi an",
    "eV": "ê lếch trôn vôn",
    "keV": "ki lô ê lếch trôn vôn",
    "MeV": "mê ga ê lếch trôn vôn",
    "Wb": "vê be",
    "mT": "mi li tét la",
    "mH": "mi li hen ri",
    "pF": "pi cô pha ra",
    "nF": "na nô pha ra",
    "mF": "mi li pha ra",
    "mC": "mi li cu lông",
    "nC": "na nô cu lông",
    "dB": "đê xi ben",
    "cal": "ca lo",
    "kcal": "ki lô ca lo",
    "Ω": "ôm",
    r"\Omega": "ôm",
    r"k\Omega": "ki lô ôm",
    r"M\Omega": "mê ga ôm",
}

# Single-letter uppercase SI units that could collide with option labels/points unless preceded by a value/unit cue.
_VALUE_GATED_TEXT_UNITS: dict[str, str] = {
    "A": "am pe",
    "C": "cu lông",
    "F": "pha ra",
    "K": "ken vin",
    "T": "tét la",
    "H": "hen ri",
}

_PRE_TEXT_UNIT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"\^\s*\{?\s*\\circ\s*\}?\s*(?:\\(?:text|mathrm|textrm)\{\s*C\s*\}|C)(?![A-Za-zÀ-ỹ0-9])"
        ),
        " độ C ",
    ),
    (re.compile(r"°\s*(?:\\(?:text|mathrm|textrm)\{\s*C\s*\}|C)(?![A-Za-zÀ-ỹ0-9])"), " độ C "),
    (re.compile(r"\^\s*\{?\s*\\circ\s*\}?"), " độ "),
    (re.compile(r"°"), " độ "),
    (re.compile(r"\\mu\s*(?:\\(?:text|mathrm|textrm)\{\s*F\s*\}|F)(?![A-Za-zÀ-ỹ0-9])"), " mi cờ rô pha ra "),
    (re.compile(r"\\mu\s*(?:\\(?:text|mathrm|textrm)\{\s*m\s*\}|m)(?![A-Za-zÀ-ỹ0-9])"), " mi cờ rô mét "),
    (re.compile(r"\\mu\s*(?:\\(?:text|mathrm|textrm)\{\s*C\s*\}|C)(?![A-Za-zÀ-ỹ0-9])"), " mi cờ rô cu lông "),
    (re.compile(r"\\mu\s*(?:\\(?:text|mathrm|textrm)\{\s*A\s*\}|A)(?![A-Za-zÀ-ỹ0-9])"), " mi cờ rô am pe "),
)

_PHYSICS_PATTERNS: tuple[tuple[re.Pattern[str], str | Callable[[re.Match[str]], str]], ...] = (
    (re.compile(r"(?<![A-Za-zÀ-ỹ])km/h(?![A-Za-zÀ-ỹ])"), " ki lô mét trên giờ "),
    (
        re.compile(r"(?<![A-Za-zÀ-ỹ])cm/s\s*\^\s*\{?\s*2\s*\}?(?![A-Za-zÀ-ỹ0-9])"),
        " xăng ti mét trên giây bình phương ",
    ),
    (
        re.compile(r"(?<![A-Za-zÀ-ỹ])m/s\s*\^\s*\{?\s*2\s*\}?(?![A-Za-zÀ-ỹ0-9])"),
        " mét trên giây bình phương ",
    ),
    (re.compile(r"(?<![A-Za-zÀ-ỹ])cm/s(?![A-Za-zÀ-ỹ0-9])"), " xăng ti mét trên giây "),
    (re.compile(r"(?<![A-Za-zÀ-ỹ])m/s(?![A-Za-zÀ-ỹ0-9])"), " mét trên giây "),
    (
        re.compile(r"(?<![A-Za-zÀ-ỹ])kg/m\s*\^\s*\{?\s*3\s*\}?(?![A-Za-zÀ-ỹ0-9])"),
        " ki lô gam trên mét khối ",
    ),
    (
        re.compile(r"(?<![A-Za-zÀ-ỹ])g/cm\s*\^\s*\{?\s*3\s*\}?(?![A-Za-zÀ-ỹ0-9])"),
        " gam trên xăng ti mét khối ",
    ),
    (re.compile(r"(?<![A-Za-zÀ-ỹ])rad/s\s*\^\s*\{?\s*2\s*\}?(?![A-Za-zÀ-ỹ0-9])"), " ra đi an trên giây bình phương "),
    (re.compile(r"(?<![A-Za-zÀ-ỹ])rad/s(?![A-Za-zÀ-ỹ0-9])"), " ra đi an trên giây "),
    (re.compile(r"(?<![A-Za-zÀ-ỹ])k\\Omega(?![A-Za-zÀ-ỹ])"), " ki lô ôm "),
    (re.compile(r"(?<![A-Za-zÀ-ỹ])M\\Omega(?![A-Za-zÀ-ỹ])"), " mê ga ôm "),
    (re.compile(r"\\Omega(?![A-Za-z])"), " ôm "),
    (re.compile(r"Ω"), " ôm "),
    (re.compile(r"(?<![A-Za-zÀ-ỹ])GHz(?![A-Za-zÀ-ỹ])"), " gi ga héc "),
    (re.compile(r"(?<![A-Za-zÀ-ỹ])kHz(?![A-Za-zÀ-ỹ])"), " ki lô héc "),
    (re.compile(r"(?<![A-Za-zÀ-ỹ])MHz(?![A-Za-zÀ-ỹ])"), " mê ga héc "),
    (re.compile(r"(?<![A-Za-zÀ-ỹ])Hz(?![A-Za-zÀ-ỹ])"), " héc "),
    (
        re.compile(r"(?<![A-Za-zÀ-ỹ])(km|dm|cm|mm)\s*\^\s*\{?\s*([23])\s*\}?(?![A-Za-zÀ-ỹ0-9])"),
        lambda m: (
            f" {_LENGTH_UNITS[m.group(1)]} {'vuông' if m.group(2) == '2' else 'khối'} "
        ),
    ),
    (re.compile(r"(?<![A-Za-zÀ-ỹ])kg(?![A-Za-zÀ-ỹ0-9])"), " ki lô gam "),
    (re.compile(r"(?<![A-Za-zÀ-ỹ])mg(?![A-Za-zÀ-ỹ0-9])"), " mi li gam "),
    (re.compile(r"(?<![A-Za-zÀ-ỹ])km(?![A-Za-zÀ-ỹ0-9])"), " ki lô mét "),
    (re.compile(r"(?<![A-Za-zÀ-ỹ])cm(?![A-Za-zÀ-ỹ0-9])"), " xăng ti mét "),
    (re.compile(r"(?<![A-Za-zÀ-ỹ])mm(?![A-Za-zÀ-ỹ0-9])"), " mi li mét "),
    (re.compile(r"(?<![A-Za-zÀ-ỹ])kWh(?![A-Za-zÀ-ỹ0-9])"), " ki lô oát giờ "),
    (re.compile(r"(?<![A-Za-zÀ-ỹ])kW(?![A-Za-zÀ-ỹ0-9])"), " ki lô oát "),
    (re.compile(r"(?<![A-Za-zÀ-ỹ])MW(?![A-Za-zÀ-ỹ0-9])"), " mê ga oát "),
    (re.compile(r"(?<![A-Za-zÀ-ỹ])kJ(?![A-Za-zÀ-ỹ0-9])"), " ki lô jun "),
    (re.compile(r"(?<![A-Za-zÀ-ỹ])kPa(?![A-Za-zÀ-ỹ0-9])"), " ki lô pát can "),
    (re.compile(r"(?<![A-Za-zÀ-ỹ])MPa(?![A-Za-zÀ-ỹ0-9])"), " mê ga pát can "),
    (re.compile(r"(?<=\d)\s*Pa(?![A-Za-zÀ-ỹ0-9])"), " pát can "),
    (re.compile(r"(?<![A-Za-zÀ-ỹ])kN(?![A-Za-zÀ-ỹ0-9])"), " ki lô niu tơn "),
    (re.compile(r"(?<=\d)\s*N(?![A-Za-zÀ-ỹ0-9])"), " niu tơn "),
    (re.compile(r"(?<=\d)\s*J(?![A-Za-zÀ-ỹ0-9])"), " jun "),
    (re.compile(r"(?<=\d)\s*W(?![A-Za-zÀ-ỹ0-9])"), " oát "),
    (re.compile(r"(?<![A-Za-zÀ-ỹ])kV(?![A-Za-zÀ-ỹ0-9])"), " ki lô vôn "),
    (re.compile(r"(?<![A-Za-zÀ-ỹ])mV(?![A-Za-zÀ-ỹ0-9])"), " mi li vôn "),
    (re.compile(r"(?<=\d)\s*V(?![A-Za-zÀ-ỹ0-9])"), " vôn "),
    (re.compile(r"(?<![A-Za-zÀ-ỹ])mA(?![A-Za-zÀ-ỹ0-9])"), " mi li am pe "),
    (re.compile(r"(?<![A-Za-zÀ-ỹ])eV(?![A-Za-zÀ-ỹ0-9])"), " ê lếch trôn vôn "),
    (re.compile(r"(?<=\d)\s*mol(?![A-Za-zÀ-ỹ0-9])"), " mon "),
    (re.compile(r"(?<=\d)\s*rad(?![A-Za-zÀ-ỹ0-9])"), " ra đi an "),
    (re.compile(r"(?<=\d)\s*atm(?![A-Za-zÀ-ỹ0-9])"), " át mốt phe "),
    (re.compile(r"(?<=\d)\s*Wb(?![A-Za-zÀ-ỹ0-9])"), " vê be "),
    (re.compile(r"(?<=\d)\s*dB(?![A-Za-zÀ-ỹ0-9])"), " đê xi ben "),
    (re.compile(r"(?<=\d)\s*kcal(?![A-Za-zÀ-ỹ0-9])"), " ki lô ca lo "),
    (re.compile(r"(?<=\d)\s*cal(?![A-Za-zÀ-ỹ0-9])"), " ca lo "),
    (re.compile(r"(?<=\d)\s*(?:ml|mL)(?![A-Za-zÀ-ỹ0-9])"), " mi li lít "),
    (re.compile(r"(?<=\d)\s+K(?![A-Za-zÀ-ỹ0-9])"), " ken vin "),
)

_LATEX_SYMBOL_MAP: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\\Leftrightarrow(?![A-Za-z])"), ", tương đương "),
    (re.compile(r"<=>"), ", tương đương "),
    (re.compile(r"\\Rightarrow(?![A-Za-z])"), ", suy ra "),
    (re.compile(r"=>"), ", suy ra "),
    (re.compile(r"\\(?:rightarrow|to)(?![A-Za-z])"), " tiến tới "),
    (re.compile(r"->"), " tiến tới "),
    (re.compile(r"\\(?:ge|geq)(?![A-Za-z])"), " lớn hơn hoặc bằng "),
    (re.compile(r">="), " lớn hơn hoặc bằng "),
    (re.compile(r"≥"), " lớn hơn hoặc bằng "),
    (re.compile(r"\\(?:le|leq)(?![A-Za-z])"), " nhỏ hơn hoặc bằng "),
    (re.compile(r"<="), " nhỏ hơn hoặc bằng "),
    (re.compile(r"≤"), " nhỏ hơn hoặc bằng "),
    (re.compile(r"\\(?:ne|neq)(?![A-Za-z])"), " khác "),
    (re.compile(r"!="), " khác "),
    (re.compile(r"≠"), " khác "),
    (re.compile(r"\\approx(?![A-Za-z])"), " xấp xỉ "),
    (re.compile(r"≈"), " xấp xỉ "),
    (re.compile(r"\\equiv(?![A-Za-z])"), " đồng dư "),
    (re.compile(r"\\pm(?![A-Za-z])"), " cộng trừ "),
    (re.compile(r"\+-"), " cộng trừ "),
    (re.compile(r"±"), " cộng trừ "),
    (re.compile(r"\\mp(?![A-Za-z])"), " trừ cộng "),
    (re.compile(r"\\(?:cdot|times)(?![A-Za-z])"), " nhân "),
    (re.compile(r"\\div(?![A-Za-z])"), " chia "),
    (re.compile(r"\+\s*\\infty(?![A-Za-z])"), " dương vô cùng "),
    (re.compile(r"-\s*\\infty(?![A-Za-z])"), " âm vô cùng "),
    (re.compile(r"\\infty(?![A-Za-z])"), " vô cùng "),
    (re.compile(r"\+∞"), " dương vô cùng "),
    (re.compile(r"-∞"), " âm vô cùng "),
    (re.compile(r"∞"), " vô cùng "),
    (re.compile(r"\\(?:varnothing|emptyset)(?![A-Za-z])"), " tập rỗng "),
    (re.compile(r"∅"), " tập rỗng "),
    (re.compile(r"\\forall(?![A-Za-z])"), " với mọi "),
    (re.compile(r"∀"), " với mọi "),
    (re.compile(r"\\exists(?![A-Za-z])"), " tồn tại "),
    (re.compile(r"∃"), " tồn tại "),
    (re.compile(r"\\notin(?![A-Za-z])"), " không thuộc "),
    (re.compile(r"∉"), " không thuộc "),
    (re.compile(r"\\in(?![A-Za-z])"), " thuộc "),
    (re.compile(r"∈"), " thuộc "),
    (re.compile(r"\\subset(?![A-Za-z])"), " là tập con của "),
    (re.compile(r"\\cup(?![A-Za-z])"), " hợp "),
    (re.compile(r"\\cap(?![A-Za-z])"), " giao "),
    (re.compile(r"\\Delta\s*'"), " đen ta phẩy "),
    (re.compile(r"Delta\s*'"), " đen ta phẩy "),
    (re.compile(r"\\Delta(?![A-Za-z])"), " đen ta "),
    (re.compile(r"Δ'"), " đen ta phẩy "),
    (re.compile(r"Δ"), " đen ta "),
    (re.compile(r"\\alpha(?![A-Za-z])"), " an pha "),
    (re.compile(r"\\beta(?![A-Za-z])"), " bê ta "),
    (re.compile(r"\\gamma(?![A-Za-z])"), " gam ma "),
    (re.compile(r"\\pi(?![A-Za-z])"), " pi "),
    (re.compile(r"π"), " pi "),
    (re.compile(r"\\theta(?![A-Za-z])"), " thê ta "),
    (re.compile(r"\\lambda(?![A-Za-z])"), " lam đa "),
    (re.compile(r"\\omega(?![A-Za-z])"), " ô mê ga "),
    (re.compile(r"\\(?:varphi|phi)(?![A-Za-z])"), " phi "),
    (re.compile(r"\\mu(?![A-Za-z])"), " muy "),
    (re.compile(r"\\sin(?![A-Za-z])"), " sin "),
    (re.compile(r"\\cos(?![A-Za-z])"), " cốt "),
    (re.compile(r"\\tan(?![A-Za-z])"), " tan "),
    (re.compile(r"\\cot(?![A-Za-z])"), " cô tan "),
    (re.compile(r"\\ln(?![A-Za-z])"), " lô ga rít tự nhiên "),
    (re.compile(r"\\log(?![A-Za-z])"), " lô ga rít "),
    (re.compile(r"\\lim(?![A-Za-z])"), " lim "),
    (re.compile(r"\\(?:quad|qquad)(?![A-Za-z])"), " "),
    (re.compile(r"\\[,;!: ]"), " "),
    (re.compile(r"\\%|%"), " phần trăm "),
    (re.compile(r"\\(?:perp|bot)(?![A-Za-z])|⊥"), " vuông góc với "),
    (re.compile(r"\\parallel(?![A-Za-z])|∥"), " song song với "),
    (re.compile(r"\\angle(?![A-Za-z])|∠"), " góc "),
    (re.compile(r"\\triangle(?![A-Za-z])|△"), " tam giác "),
    (re.compile(r"\\cong(?![A-Za-z])|≅"), " bằng nhau "),
    (re.compile(r"\\sim(?![A-Za-z])|∼"), " đồng dạng "),
    (re.compile(r"\\propto(?![A-Za-z])"), " tỉ lệ với "),
    (re.compile(r"\\because(?![A-Za-z])"), " vì "),
    (re.compile(r"\\(?:therefore|implies)(?![A-Za-z])"), ", suy ra "),
    (re.compile(r"\\iff(?![A-Za-z])"), ", tương đương "),
    (re.compile(r"\\(?:subseteq|subsetneq)(?![A-Za-z])"), " là tập con của "),
    (re.compile(r"\\(?:supset|supseteq)(?![A-Za-z])"), " chứa "),
    (re.compile(r"\\setminus(?![A-Za-z])"), " trừ "),
    (re.compile(r"\\(?:land|wedge)(?![A-Za-z])"), " và "),
    (re.compile(r"\\(?:lor|vee)(?![A-Za-z])"), " hoặc "),
    (re.compile(r"\\(?:neg|lnot)(?![A-Za-z])"), " không "),
    (re.compile(r"\\mid(?![A-Za-z])"), " sao cho "),
    (re.compile(r"\\(?:ldots|cdots|dots|vdots|ddots)(?![A-Za-z])"), " và cứ thế "),
    (re.compile(r"\\prime(?![A-Za-z])"), " phẩy "),
    (re.compile(r"\\circ(?![A-Za-z])"), " hợp với "),
    (re.compile(r"\\partial(?![A-Za-z])"), " đạo hàm riêng "),
    (re.compile(r"\\nabla(?![A-Za-z])"), " na bla "),
    (re.compile(r"\\(?:sum)(?![A-Za-z])|∑"), " tổng "),
    (re.compile(r"\\(?:prod)(?![A-Za-z])"), " tích "),
    (re.compile(r"\\int(?![A-Za-z])|∫"), " tích phân "),
    (re.compile(r"\\rho(?![A-Za-z])"), " rô "),
    (re.compile(r"\\[Ss]igma(?![A-Za-z])"), " xích ma "),
    (re.compile(r"\\tau(?![A-Za-z])"), " tau "),
    (re.compile(r"\\eta(?![A-Za-z])"), " ê ta "),
    (re.compile(r"\\(?:varepsilon|epsilon)(?![A-Za-z])"), " ép xi lon "),
    (re.compile(r"\\delta(?![A-Za-z])"), " đen ta "),
    (re.compile(r"\\nu(?![A-Za-z])"), " nuy "),
    (re.compile(r"\\[Pp]si(?![A-Za-z])"), " xi "),
    (re.compile(r"\\Phi(?![A-Za-z])"), " phi "),
    (re.compile(r"\\kappa(?![A-Za-z])"), " ka pa "),
    (re.compile(r"\\xi(?![A-Za-z])"), " xi "),
    (re.compile(r"\\arcsin(?![A-Za-z])"), " ác sin "),
    (re.compile(r"\\arccos(?![A-Za-z])"), " ác cốt "),
    (re.compile(r"\\arctan(?![A-Za-z])"), " ác tan "),
    (re.compile(r"\\sec(?![A-Za-z])"), " sếch "),
    (re.compile(r"\\csc(?![A-Za-z])"), " cô sếch "),
    (re.compile(r"\\max(?![A-Za-z])"), " lớn nhất "),
    (re.compile(r"\\min(?![A-Za-z])"), " nhỏ nhất "),
    (re.compile(r"\\gcd(?![A-Za-z])"), " ước chung lớn nhất "),
    (re.compile(r"\\det(?![A-Za-z])"), " định thức "),
    (re.compile(r"\\exp(?![A-Za-z])"), " mũ của số ê "),
    (re.compile(r"\\[\|]"), " "),
    (re.compile(r"[⇒]"), ", suy ra "),
    (re.compile(r"[⇔]"), ", tương đương "),
    (re.compile(r"√"), " căn bậc hai của "),
    (re.compile(r"[·×]"), " nhân "),
    (re.compile(r"÷"), " chia "),
    (re.compile(r"∪"), " hợp "),
    (re.compile(r"∩"), " giao "),
    (re.compile(r"⊂"), " là tập con của "),
    (re.compile(r"~"), " "),
)

_ACCENT_CMD_RE = re.compile(
    r"\\(vec|overrightarrow|overleftarrow|widehat|hat|overline|bar|dot|ddot|widetilde|tilde)\b"
)
_ACCENT_PREFIX: dict[str, str] = {
    "vec": "véc tơ ",
    "overrightarrow": "véc tơ ",
    "overleftarrow": "véc tơ ",
    "widehat": "góc ",
    "hat": "góc ",
}
_ACCENT_SUFFIX: dict[str, str] = {
    "overline": " ngang",
    "bar": " ngang",
    "dot": " chấm",
    "ddot": " hai chấm",
    "widetilde": " ngã",
    "tilde": " ngã",
}
_NOOP_CMD_RE = re.compile(
    r"\\(?:displaystyle|textstyle|scriptstyle|limits|nolimits|bigl|bigr|Bigl|Bigr|biggl|biggr|"
    r"Biggl|Biggr|bigg|Bigg|big|Big|middle|hfill|noindent|centering)(?![A-Za-z])"
    r"|\\hspace\*?\{[^{}]*\}"
)
_PASSTHROUGH_CMD_RE = re.compile(
    r"\\(?:text|mathrm|textbf|textit|mathbf|textrm|textsf|textnormal|mbox|mathit|mathsf|mathcal|"
    r"mathscr|mathfrak|operatorname|boxed|underline|bm|boldsymbol|emph)\b"
)

_THOUSANDS_COMMA_RE = re.compile(r"(?<![\d,.])\d{1,3}(?:,\d{3}){2,}(?!\d|,\d)")
_BRACED_DECIMAL_RE = re.compile(r"(\d)\s*\{\s*[,.]\s*\}\s*(\d)")
# Decimal comma (`3,5`). Lists with spaces (`1, 2`), chained lists (`1,2,3`) and
# point coordinates (`A(1,2)`) are left alone.
_DECIMAL_COMMA_RE = re.compile(r"(?<![\d,.])(?<![A-Za-z]\()(\d+),(\d+)(?!\d|,\d)")
_NON_VAR_LETTER_RUNS: frozenset[str] = frozenset({"st", "nd", "rd", "th", "pm", "am", "ml", "mol"})

_MATH_SEGMENT_SPLIT_RE = re.compile(
    r"(\$\$.*?\$\$|\$.*?\$|\\\(.*?\\\)|\\\[.*?\\\])",
    re.DOTALL,
)
_PROSE_NUM_PAIR_RE = re.compile(
    r"(?<![A-Za-zÀ-ỹ0-9_.,\-])(\d+(?:[.,]\d+)?)\s*([-–])\s*(\d+(?:[.,]\d+)?)(?![A-Za-zÀ-ỹ0-9_.,\-])"
)
_MATH_LEFT_GUARD_RE = re.compile(
    r"(?:[=<>+\-*/^_(\[{]|<=|>=|!=|<=>|=>|->|"
    r"\\(?:le|leq|ge|geq|ne|neq|approx|equiv|pm|mp|cdot|times|div|to|rightarrow|Rightarrow|Leftrightarrow)|"
    r"\b(?:bằng|cộng|trừ|nhân|chia|tính|hiệu))\s*$",
    re.IGNORECASE,
)
_MATH_RIGHT_GUARD_RE = re.compile(
    r"^\s*(?:[=<>+\-*/^_)\]}]|<=|>=|!=|<=>|=>|->|"
    r"\\(?:le|leq|ge|geq|ne|neq|approx|equiv|pm|mp|cdot|times|div|to|rightarrow|Rightarrow|Leftrightarrow)|"
    r"\b(?:bằng|đến|tới)\b)",
    re.IGNORECASE,
)
_PROSE_RANGE_LEFT_RE = re.compile(
    r"(?:^|[^\wÀ-ỹ])(?:từ|khoảng|tầm|chừng|cỡ|lớp|khối|toán|vật\s*lý|vật\s*lí|lý|lí|hóa|sinh|văn|anh|sử|địa|khtn|"
    r"câu|bài|bước|ý|phần|mục|chương|chuyên\s*đề|trang|dòng|đoạn|nhóm|mức|cấp|vòng|"
    r"năm|tháng|ngày|tuần|thứ|ca|tiết|buổi|giai\s*đoạn|thế\s*kỷ|thế\s*kỉ)\s*$",
    re.IGNORECASE,
)
_PROSE_RANGE_RIGHT_RE = re.compile(
    r"^\s*(?:bước|lần(?!\s+lượt)|cách|trường\s*hợp|ví\s*dụ|dạng|loại|bài|câu|ý|dòng|trang|chương|phần|mục|"
    r"điểm|nghiệm|ẩn|phương\s*trình|phút|giây|giờ|tiếng|ngày|tuần|tháng|năm|tuổi|"
    r"học\s*sinh|bạn|em|người|nhóm|vòng|tiết|buổi|ca|tờ|quyển|cuốn|phần\s*trăm|"
    r"km/h|m/s|kg|mg|km|cm|mm|kW|kJ)(?![A-Za-zÀ-ỹ0-9_])|^\s*%",
    re.IGNORECASE,
)
_TEXT_UNIT_CMD_RE = re.compile(
    r"\\(?:text|mathrm|textrm|mathsf)\s*\{([^{}]+)\}(?:\s*\^\s*\{?\s*([+-]?\d+)\s*\}?)?"
)
_TEXT_UNIT_DIV_MERGE_RE = re.compile(
    r"\\(?:text|mathrm|textrm|mathsf)\s*\{\s*([A-Za-z0-9^]+)\s*\}\s*/\s*"
    r"\\(?:text|mathrm|textrm|mathsf)\s*\{\s*([A-Za-z0-9^]+)\s*\}"
)
_LABEL_BEFORE_UNIT_RE = re.compile(
    r"\b(?:đáp\s*án|phương\s*án|chọn|câu|ý|điểm|đỉnh|góc|tam\s*giác)\s*$",
    re.IGNORECASE,
)
_VALUE_BEFORE_UNIT_RE = re.compile(
    r"(?:\d|\)|\}|/|\bđơn\s*vị(?:\s*là)?)\s*$",
    re.IGNORECASE,
)

_BLACKBOARD_SETS: dict[str, str] = {
    "R": "tập số thực",
    "Z": "tập số nguyên",
    "N": "tập số tự nhiên",
    "Q": "tập số hữu tỷ",
    "C": "tập số phức",
}


class VietnameseMathTTSNormalizer:
    """Recursive parser + rule-based normalizer from LaTeX/Math/Physics to Vietnamese TTS."""

    # Approved distilled lexicon: (boundary regex, spoken form). Empty unless explicitly loaded.
    _lexicon: tuple[tuple[re.Pattern[str], str], ...] = ()

    def set_lexicon(self, rules: list[tuple[re.Pattern[str], str]]) -> None:
        self._lexicon = tuple(rules)

    def normalize(self, text: str) -> str:
        """Convert mixed Vietnamese prose and LaTeX math into clean Vietnamese speech."""
        if not self._lexicon:
            return self._normalize_core(text, ())
        return self._normalize_core(text, self._lexicon)

    def _normalize_core(self, text: str, lexicon: tuple[tuple[re.Pattern[str], str], ...]) -> str:
        """Core pipeline; `lexicon` rules are applied as protected placeholders after math delimiters are stripped."""
        if not text or not text.strip():
            return ""

        s = text.strip()
        # 0. Resolve LaTeX braced decimal commas (`9{,}8` -> `9.8`) and prose numeric ranges (`lớp 9-10`, `từ 2-3 bước`)
        # before math delimiters are stripped so math expressions inside `$...$` always stay subtraction.
        s = _BRACED_DECIMAL_RE.sub(r"\1.\2", s)
        s = self._expand_prose_numeric_ranges(s)

        # 1. Strip display/inline math delimiters while keeping natural boundaries
        s = re.sub(r"\$\$(.*?)\$\$", r" \1 ", s, flags=re.DOTALL)
        s = re.sub(r"\$(.*?)\$", r" \1 ", s, flags=re.DOTALL)
        s = s.replace(r"\(", " ").replace(r"\)", " ")
        s = s.replace(r"\[", " ").replace(r"\]", " ")
        s = s.replace("\u2212", "-").replace("²", "^2").replace("³", "^3")
        placeholders: list[str] = []
        for rule_idx, (rule_re, spoken) in enumerate(lexicon):
            def _protect(_m: re.Match[str], idx: int = rule_idx) -> str:
                return f" {chr(_LEXICON_PLACEHOLDER_BASE + idx)} "

            s = rule_re.sub(_protect, s)
            placeholders.append(spoken)
        s = _THOUSANDS_COMMA_RE.sub(lambda m: m.group(0).replace(",", ""), s)
        s = _DECIMAL_COMMA_RE.sub(r"\1.\2", s)

        # 2. Remove \left and \right sizing directives and LaTeX spacing commands before structural parsing
        s = re.sub(r"\\(?:left|right)\s*([()\[\]|.])", r"\1", s)
        s = re.sub(r"\\(?:left|right)(?=\\\{|\\\})", "", s)
        s = _NOOP_CMD_RE.sub(" ", s)
        s = re.sub(r"\\(?:quad|qquad)(?![A-Za-z])|\\[,;!: ]", " ", s)

        # 3. Expand \begin{cases}...\end{cases}
        s = re.sub(
            r"\\begin\{cases\}(.*?)\\end\{cases\}",
            self._replace_cases_env,
            s,
            flags=re.DOTALL,
        )

        # 4. Expand physics units (including units inside \text{} / \mathrm{}) early before `/` and `^` are split
        for pre_pat, pre_rep in _PRE_TEXT_UNIT_PATTERNS:
            s = pre_pat.sub(pre_rep, s)
        s = self._expand_text_units(s)
        for pattern, replacement in _PHYSICS_PATTERNS:
            s = pattern.sub(replacement, s)  # type: ignore[arg-type]

        # 5. Expand abbreviations
        for pattern, replacement in _TEXT_ABBREVIATIONS:
            s = pattern.sub(replacement, s)

        # 6. Expand escaped set braces \{ ... \} before brace parsing
        s = re.sub(r"\\\{([^{}]*?)\\\}", self._replace_escaped_set, s)

        # 7. Recursively expand braced LaTeX commands (\text, \mathbb, \frac, \sqrt)
        s = self._expand_latex_commands(s)

        # 8. Expand absolute value bars |...|
        s = self._expand_absolute_values(s)

        # 9. Expand subscripts (e.g. x_1, x_{12}) BEFORE powers (so x_1^2 -> ích một bình phương)
        s = self._expand_subscripts(s)

        # 10. Expand superscripts / powers (e.g. (x-2)^2, x^2, x^3, x^n, 10^{-3})
        s = self._expand_powers(s)

        # 11. Expand LaTeX relational, logical, Greek, and function tokens
        for pattern, replacement in _LATEX_SYMBOL_MAP:
            s = pattern.sub(replacement, s)

        # 12. Expand simple inline fractions like 1/2 or a/b (excluding dates/URLs)
        s = self._expand_slash_fractions(s)

        # 13. Expand implicit multiplication (e.g. 2x -> 2 ích, 3m -> 3 m) & math operators
        s = self._expand_math_tokens_and_operators(s)

        # 14. Convert standalone numeric literals into Vietnamese spoken words
        s = re.sub(
            r"(?<![A-Za-zÀ-ỹ0-9])(\d+(?:\.\d+)?)(?![A-Za-zÀ-ỹ0-9])",
            lambda m: number_str_to_vietnamese(m.group(1)),
            s,
        )

        # 15. Final zero-leak safety net: purge any residual forbidden LaTeX characters
        for rule_idx, spoken in enumerate(placeholders):
            s = s.replace(chr(_LEXICON_PLACEHOLDER_BASE + rule_idx), spoken)
        s = self._purge_residual_latex(s)

        return s

    def _expand_prose_numeric_ranges(self, text: str) -> str:
        """Convert prose numeric intervals (`từ 2-3 bước`, `lớp 9-10`) to `đến` while preserving math subtraction."""
        parts = _MATH_SEGMENT_SPLIT_RE.split(text)
        for idx in range(0, len(parts), 2):
            seg = parts[idx]
            if not seg or ("-" not in seg and "–" not in seg):
                continue

            def _replace_pair(match: re.Match[str], src: str = seg) -> str:
                left_num, _dash, right_num = match.group(1), match.group(2), match.group(3)
                try:
                    if float(left_num.replace(",", ".")) >= float(right_num.replace(",", ".")):
                        return match.group(0)
                except ValueError:
                    return match.group(0)
                before = src[: match.start()]
                after = src[match.end() :]
                if _MATH_LEFT_GUARD_RE.search(before) or _MATH_RIGHT_GUARD_RE.search(after):
                    return match.group(0)
                if _PROSE_RANGE_LEFT_RE.search(before) or _PROSE_RANGE_RIGHT_RE.search(after):
                    return f"{left_num} đến {right_num}"
                return match.group(0)

            parts[idx] = _PROSE_NUM_PAIR_RE.sub(_replace_pair, seg)
        return "".join(parts)

    def _resolve_spoken_unit(
        self,
        unit_raw: str,
        outer_exp: str | None,
        preceded_by_value: bool,
        preceded_by_label: bool,
    ) -> tuple[str, bool] | None:
        """Map a unit string inside `\\text{...}` (plus optional trailing exponent) to spoken Vietnamese.

        Returns (spoken_phrase, outer_exp_consumed) or None if not a recognized unit.
        """
        cleaned = re.sub(r"\s+", "", unit_raw.replace(r"\cdot", "."))
        cleaned = re.sub(r"\^\{([+-]?\d+)\}", r"^\1", cleaned)
        if not cleaned or preceded_by_label:
            return None

        candidate_with_exp = f"{cleaned}^{outer_exp}" if outer_exp else cleaned
        if candidate_with_exp in _TEXT_UNIT_EXACT:
            return _TEXT_UNIT_EXACT[candidate_with_exp], True

        # Area / volume powers on length units (`\text{m}^2`, `\text{cm^3}`, `\text{dm}^3`)
        len_pow = re.fullmatch(r"(km|m|dm|cm|mm)\^([23])", candidate_with_exp)
        if len_pow:
            dim_word = "vuông" if len_pow.group(2) == "2" else "khối"
            return f"{_LENGTH_UNITS[len_pow.group(1)]} {dim_word}", True

        base_spoken: str | None = None
        if cleaned in _TEXT_UNIT_EXACT:
            base_spoken = _TEXT_UNIT_EXACT[cleaned]
        elif cleaned in _VALUE_GATED_TEXT_UNITS and preceded_by_value:
            base_spoken = _VALUE_GATED_TEXT_UNITS[cleaned]

        if base_spoken is None:
            return None
        return base_spoken, False

    def _expand_text_units(self, text: str) -> str:
        r"""Expand SI and physics units wrapped in `\text{...}` or `\mathrm{...}`."""
        s = _TEXT_UNIT_DIV_MERGE_RE.sub(r"\\text{\1/\2}", text)

        def _repl(match: re.Match[str]) -> str:
            raw_inner = match.group(1).strip()
            outer_exp = match.group(2)
            before = s[: match.start()]
            preceded_by_label = bool(_LABEL_BEFORE_UNIT_RE.search(before))
            preceded_by_value = bool(_VALUE_BEFORE_UNIT_RE.search(before))

            # Handle `<number> <unit>` both inside `\text{9.8 N}` / `\text{5 m}`
            num_unit = re.fullmatch(r"([+-]?\d+(?:\.\d+)?)\s+(.+)", raw_inner)
            if num_unit and not preceded_by_label:
                resolved = self._resolve_spoken_unit(
                    num_unit.group(2),
                    outer_exp,
                    preceded_by_value=True,
                    preceded_by_label=False,
                )
                if resolved is not None:
                    spoken, consumed = resolved
                    if outer_exp and not consumed:
                        return f" {num_unit.group(1)} {spoken} {self._format_exponent_phrase(outer_exp)} "
                    return f" {num_unit.group(1)} {spoken} "

            resolved = self._resolve_spoken_unit(
                raw_inner,
                outer_exp,
                preceded_by_value=preceded_by_value,
                preceded_by_label=preceded_by_label,
            )
            if resolved is None:
                return match.group(0)
            spoken, consumed = resolved
            if outer_exp and not consumed:
                return f" {spoken} {self._format_exponent_phrase(outer_exp)} "
            return f" {spoken} "

        return _TEXT_UNIT_CMD_RE.sub(_repl, s)

    def _replace_cases_env(self, match: re.Match[str]) -> str:
        body = match.group(1)
        raw_rows = re.split(r"\\\\", body)
        cleaned_rows = [row.replace("&", " ").strip() for row in raw_rows if row.strip()]
        return " hệ gồm " + "; và ".join(cleaned_rows) + " "

    def _replace_escaped_set(self, match: re.Match[str]) -> str:
        inner = match.group(1).strip()
        if not inner:
            return " tập rỗng "
        inner_clean = inner.replace(";", ", ")
        return f" tập hợp gồm {inner_clean} "

    def _expand_latex_commands(self, text: str) -> str:
        r"""Iteratively and recursively resolve \text, \mathbb, \frac, \dfrac, \tfrac, \sqrt."""
        s = text
        for _ in range(15):
            changed = False

            # \vec{u}, \overrightarrow{AB}, \widehat{ABC}, \overline{x}, ...
            acc_match = _ACCENT_CMD_RE.search(s)
            if acc_match:
                name = acc_match.group(1)
                acc_ext = _extract_braced(s, acc_match.end())
                acc_end = acc_match.end()
                if acc_ext is not None:
                    acc_inner, acc_end = acc_ext
                else:
                    bare_acc = re.match(r"\s*([A-Za-z0-9])", s[acc_end:])
                    acc_inner = bare_acc.group(1) if bare_acc else ""
                    acc_end += bare_acc.end() if bare_acc else 0
                prefix = _ACCENT_PREFIX.get(name, "")
                suffix = _ACCENT_SUFFIX.get(name, "")
                s = s[: acc_match.start()] + f" {prefix}{acc_inner}{suffix} " + s[acc_end:]
                changed = True
                continue

            # \text{...}, \mathrm{...}, \textbf{...}, \textit{...}, \mathcal{...}, ...
            cmd_match = _PASSTHROUGH_CMD_RE.search(s)
            if cmd_match:
                extracted = _extract_braced(s, cmd_match.end())
                if extracted is not None:
                    inner, next_idx = extracted
                    for pat, rep in _TEXT_ABBREVIATIONS:
                        inner = pat.sub(rep, inner)
                    s = s[: cmd_match.start()] + f" {inner} " + s[next_idx:]
                    changed = True
                    continue

            # \mathbb{R}, \mathbb{Z}, ...
            bb_match = re.search(r"\\mathbb\b", s)
            if bb_match:
                extracted = _extract_braced(s, bb_match.end())
                if extracted is not None:
                    inner, next_idx = extracted
                    key = inner.strip()
                    spoken = _BLACKBOARD_SETS.get(key, key)
                    s = s[: bb_match.start()] + f" {spoken} " + s[next_idx:]
                    changed = True
                    continue

            # \frac{num}{den}, \dfrac{num}{den}, \tfrac{num}{den}
            frac_match = re.search(r"\\[dt]?frac\b", s)
            if frac_match:
                num_ext = _extract_braced(s, frac_match.end())
                if num_ext is not None:
                    num_raw, after_num = num_ext
                    den_ext = _extract_braced(s, after_num)
                    if den_ext is not None:
                        den_raw, after_den = den_ext
                        num_norm = self.normalize(num_raw)
                        den_norm = self.normalize(den_raw)
                        if num_raw.strip().isdigit() and den_raw.strip().isdigit():
                            den_spoken = "tư" if den_raw.strip() == "4" and num_raw.strip() != "4" else den_norm
                            repl = f" {num_norm} phần {den_spoken} "
                        else:
                            repl = f" {num_norm} trên {den_norm} "
                        s = s[: frac_match.start()] + repl + s[after_den:]
                        changed = True
                        continue

            # \sqrt[k]{expr} or \sqrt{expr}
            sqrt_match = re.search(r"\\sqrt\b", s)
            if sqrt_match:
                opt_deg = _extract_bracketed(s, sqrt_match.end())
                if opt_deg is not None:
                    deg_raw, after_deg = opt_deg
                    rad_ext = _extract_braced(s, after_deg)
                    if rad_ext is not None:
                        rad_raw, after_rad = rad_ext
                        deg_norm = self.normalize(deg_raw)
                        rad_norm = self.normalize(rad_raw)
                        repl = f" căn bậc {deg_norm} của {rad_norm} "
                        s = s[: sqrt_match.start()] + repl + s[after_rad:]
                        changed = True
                        continue
                else:
                    rad_ext = _extract_braced(s, sqrt_match.end())
                    if rad_ext is not None:
                        rad_raw, after_rad = rad_ext
                        rad_norm = self.normalize(rad_raw)
                        repl = f" căn bậc hai của {rad_norm} "
                        s = s[: sqrt_match.start()] + repl + s[after_rad:]
                        changed = True
                        continue
                    # Bare \sqrt x or \sqrt 2 without braces
                    bare_match = re.match(r"\s*([A-Za-z0-9]+)", s[sqrt_match.end() :])
                    if bare_match:
                        rad_norm = self.normalize(bare_match.group(1))
                        after_bare = sqrt_match.end() + bare_match.end()
                        s = s[: sqrt_match.start()] + f" căn bậc hai của {rad_norm} " + s[after_bare:]
                        changed = True
                        continue

            if not changed:
                break
        return s

    def _expand_absolute_values(self, text: str) -> str:
        s = text
        # Iteratively replace innermost |...| pairs
        for _ in range(5):
            new_s = re.sub(
                r"\|([^|]+)\|",
                lambda m: f" trị tuyệt đối của {self.normalize(m.group(1))} ",
                s,
            )
            if new_s == s:
                break
            s = new_s
        return s

    def _expand_subscripts(self, text: str) -> str:
        def _sub_braced(match: re.Match[str]) -> str:
            base = self._speak_single_var(match.group(1))
            sub = self.normalize(match.group(2))
            return f"{base} {sub}"

        def _sub_simple(match: re.Match[str]) -> str:
            base = self._speak_single_var(match.group(1))
            sub = self.normalize(match.group(2))
            return f"{base} {sub}"

        s = re.sub(r"\b([A-Za-z])\s*_\s*\{([^{}]+)\}", _sub_braced, text)
        s = re.sub(r"\b([A-Za-z])\s*_\s*([A-Za-z0-9]+)", _sub_simple, s)
        return s

    def _format_exponent_phrase(self, exp_raw: str) -> str:
        cleaned = exp_raw.strip()
        if cleaned == "2":
            return "bình phương"
        if cleaned == "3":
            return "mũ ba"
        exp_norm = self.normalize(cleaned)
        return f"mũ {exp_norm}"

    def _expand_powers(self, text: str) -> str:
        s = text

        # 1. Parenthesized base with braced exponent: (x - 2)^{2n}
        def _paren_braced(match: re.Match[str]) -> str:
            inner = self.normalize(match.group(1))
            exp_phrase = self._format_exponent_phrase(match.group(2))
            return f" mở ngoặc {inner} đóng ngoặc tất cả {exp_phrase} "

        # 2. Parenthesized base with simple exponent: (x - 2)^2
        def _paren_simple(match: re.Match[str]) -> str:
            inner = self.normalize(match.group(1))
            exp_phrase = self._format_exponent_phrase(match.group(2))
            return f" mở ngoặc {inner} đóng ngoặc tất cả {exp_phrase} "

        s = re.sub(r"\(([^()]+)\)\s*\^\s*\{([^{}]+)\}", _paren_braced, s)
        s = re.sub(r"\(([^()]+)\)\s*\^\s*([+-]?\w+)", _paren_simple, s)

        # 3. Subscripted or already-expanded token or single token with braced exponent: x^{n+1}
        def _token_braced(match: re.Match[str]) -> str:
            raw_base = match.group(1)
            base_spoken = self._speak_base_token(raw_base)
            exp_phrase = self._format_exponent_phrase(match.group(2))
            return f"{base_spoken} {exp_phrase}"

        def _token_simple(match: re.Match[str]) -> str:
            raw_base = match.group(1)
            base_spoken = self._speak_base_token(raw_base)
            exp_phrase = self._format_exponent_phrase(match.group(2))
            return f"{base_spoken} {exp_phrase}"

        s = re.sub(r"([A-Za-zÀ-ỹ0-9]+)\s*\^\s*\{([^{}]+)\}", _token_braced, s)
        s = re.sub(r"([A-Za-zÀ-ỹ0-9]+)\s*\^\s*([+-]?[A-Za-z0-9]+)", _token_simple, s)
        return s

    def _speak_single_var(self, token: str) -> str:
        if token == "x":
            return "ích"
        return token

    def _speak_base_token(self, token: str) -> str:
        # Handle coefficient + variable like 2x^2 -> hai ích bình phương, 2m^2 -> hai m bình phương
        coeff_match = re.fullmatch(r"(\d+)([A-Za-z])", token)
        if coeff_match:
            num_part = number_str_to_vietnamese(coeff_match.group(1))
            var_part = self._speak_single_var(coeff_match.group(2))
            return f"{num_part} {var_part}"
        if token.isdigit():
            return number_str_to_vietnamese(token)
        if token == "x":
            return "ích"
        return token

    def _expand_slash_fractions(self, text: str) -> str:
        def _num_frac(match: re.Match[str]) -> str:
            num_s, den_s = match.group(1), match.group(2)
            num_w = number_str_to_vietnamese(num_s)
            den_w = "tư" if den_s == "4" and num_s != "4" else number_str_to_vietnamese(den_s)
            return f"{num_w} phần {den_w}"

        def _var_frac(match: re.Match[str]) -> str:
            left = self._speak_single_var(match.group(1))
            right = self._speak_single_var(match.group(2))
            return f"{left} trên {right}"

        s = re.sub(r"(?<![A-Za-z0-9/])(\d+)\s*/\s*(\d+)(?![A-Za-z0-9/])", _num_frac, text)
        s = re.sub(r"\b([a-zA-Z])\s*/\s*([a-zA-Z])\b", _var_frac, s)
        return s

    def _expand_math_tokens_and_operators(self, text: str) -> str:
        s = text

        # Function prime notation: f'(x) -> f phẩy của ích, y' -> y phẩy
        s = re.sub(r"\b([fghy])\s*'\s*\(\s*x\s*\)", r"\1 phẩy của ích", s)
        s = re.sub(r"\b([fghy])\s*'", r"\1 phẩy", s)

        # Implicit multiplication between number and variable: 2x -> hai ích, 0,5x -> không phẩy năm ích
        s = re.sub(
            r"(?<![A-Za-zÀ-ỹ0-9.])(\d+(?:\.\d+)?)([xyzmnabckt])\b",
            lambda m: f"{number_str_to_vietnamese(m.group(1))} {self._speak_single_var(m.group(2))}",
            s,
        )
        # Adjacent variables x1x2 or x_1 x_2 already expanded, handle xy or mx in algebra: 2mx -> hai m ích
        # Digit + 2-3 variable letters: 4ac -> bốn a c (units were already expanded earlier)
        def _digits_then_vars(m: re.Match[str]) -> str:
            letters = m.group(2)
            if letters in _NON_VAR_LETTER_RUNS:
                return m.group(0)
            spoken = " ".join(self._speak_single_var(ch) for ch in letters)
            return f"{number_str_to_vietnamese(m.group(1))} {spoken}"

        s = re.sub(r"(?<![A-Za-zÀ-ỹ0-9.])(\d+(?:\.\d+)?)([a-z]{2,3})\b", _digits_then_vars, s)
        s = re.sub(
            r"(?<![A-Za-zÀ-ỹ0-9.])(\d+(?:\.\d+)?)m\s*x\b",
            lambda m: f"{number_str_to_vietnamese(m.group(1))} m ích",
            s,
        )
        s = re.sub(r"\bm\s*x\b", "m ích", s)

        # Standalone math variable x -> ích
        s = re.sub(r"(?<![A-Za-zÀ-ỹ])x(?![A-Za-zÀ-ỹ])", "ích", s)

        # Comparison and arithmetic operators
        s = s.replace("=", " bằng ")
        s = s.replace(">", " lớn hơn ")
        s = s.replace("<", " nhỏ hơn ")
        s = s.replace("+", " cộng ")
        s = s.replace("*", " nhân ")

        # Distinguish unary negative number (e.g. "bằng -2", "(-3,5)", "start -5") from binary subtraction
        s = re.sub(
            r"(^|[\(\[\{,;:]|\b(?:bằng|lớn hơn|nhỏ hơn|khác|hoặc bằng|tương đương|suy ra|của|gồm|tới|đến))\s*-\s*(\d+(?:\.\d+)?)",
            lambda m: f"{m.group(1)} âm {number_str_to_vietnamese(m.group(2))}",
            s,
        )
        # Unary minus before variable or opening paren: -(x - 3), (-m)
        s = re.sub(
            r"(^|[\(\[\{,;:]|\b(?:bằng|lớn hơn|nhỏ hơn|khác|hoặc bằng|tương đương|suy ra|của))\s*-\s*(?=[A-Za-zÀ-ỹ\(])",
            r"\1 trừ ",
            s,
        )

        # Binary minus: do NOT touch lexical hyphens inside multi-letter words (e.g. Vi-ét, mini-game, 1:1)
        # Replace `-` when surrounded by spaces OR adjacent to numbers / math variable "ích" / single-letter vars / parens
        s = re.sub(r"\s+-\s+", " trừ ", s)
        # Left operand may also be a spoken power/subscript ("bình phương", "mũ n", "một"): b^2-4ac
        s = re.sub(
            r"(\d|\)|\bích\b|\b[yzmnabckt]\b|bình phương|\bmũ \w+|"
            r"\b(?:không|một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười)\b)"
            r"\s*-\s*(?=\d|\(|\bích\b|\b[yzmnabckt]\b|"
            r"\b(?:không|một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười)\b)",
            r"\1 trừ ",
            s,
        )

        # Remaining parentheses inside math expressions? Keep natural commas/pauses or spoken parens only when needed;
        # note parentheses `(` `)` are standard punctuation that Vietnamese TTS pauses on naturally.
        return s

    def _purge_residual_latex(self, text: str) -> str:
        s = text
        # Strip any unknown \command while keeping readable letters if meaningful
        s = re.sub(r"\\[A-Za-z]+", " ", s)
        s = s.replace("\\", " ")
        s = s.replace("$", " ")
        s = s.replace("^", " mũ ")
        s = s.replace("_", " ")
        s = s.replace("{", " ").replace("}", " ")

        # Normalize spaces and punctuation
        s = re.sub(r"\s+", " ", s).strip()
        s = re.sub(r"\s+([,.;:?!])", r"\1", s)
        s = re.sub(r"(?<=[^\s,]),(?=[^\s,])", ", ", s)
        s = re.sub(r",\s*,+", ",", s)
        s = re.sub(r"^,\s*", "", s)
        return s


_default_normalizer = VietnameseMathTTSNormalizer()


_LEXICON_PLACEHOLDER_BASE = 0xE100  # private-use code points protect lexicon output from later rules
_LEXICON_FORBIDDEN_CHARS = frozenset("\\$^_{}")


def load_distilled_lexicon(path: str | Path, normalizer: Optional[VietnameseMathTTSNormalizer] = None) -> int:
    """Load approved distilled pronunciation entries into `normalizer` (default: the module one).

    Only `approved=True` entries are used; entries whose spoken form still holds LaTeX characters are
    dropped; patterns already handled by the built-in rules are never overridden. A missing or corrupt
    file is ignored. Returns the number of active rules. Never called automatically at import.
    """
    target = normalizer or _default_normalizer
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        items = raw["items"] if isinstance(raw, dict) else raw
        if not isinstance(items, list):
            return 0
    except Exception:  # noqa: BLE001 - lexicon is optional
        return 0

    base = VietnameseMathTTSNormalizer()  # lexicon-free reference used to detect existing rules
    rules: list[tuple[int, re.Pattern[str], str]] = []
    for item in items:
        if not isinstance(item, dict) or item.get("approved") is not True:
            continue
        pattern, spoken = item.get("latex_pattern"), item.get("spoken_vi")
        if not isinstance(pattern, str) or not isinstance(spoken, str):
            continue
        pattern, spoken = pattern.strip(), " ".join(spoken.split())
        if not pattern or not spoken or any(ch in _LEXICON_FORBIDDEN_CHARS for ch in spoken):
            continue
        # Existing behaviour wins: if built-in rules change the pattern beyond residual purging, skip it.
        if base.normalize(pattern) != base._purge_residual_latex(pattern):
            continue
        compiled = re.compile(
            r"(?<![A-Za-z0-9_\\À-ỹ])" + re.escape(pattern) + r"(?![A-Za-z0-9_À-ỹ])"
        )
        rules.append((len(pattern), compiled, spoken))
    rules.sort(key=lambda r: -r[0])  # longest pattern first
    target.set_lexicon([(rx, sp) for _, rx, sp in rules])
    return len(rules)


def normalize_vietnamese_math_tts(text: str) -> str:
    """Normalize LaTeX and scientific expressions into natural Vietnamese speech."""
    return _default_normalizer.normalize(text)
