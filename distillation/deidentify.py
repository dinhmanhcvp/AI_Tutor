"""De-identification rules: teacher/brand names, contacts, prices and advertising.

Matching runs on a folded copy of the text (NFKD, no diacritics, no zero-width, lowercase)
with an index map back to the original, so every spelling variant shares one rule set.
Names can be replaced; every other finding means the asset must be dropped.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from typing import Any, Literal, NamedTuple

HitKind = Literal["name", "contact", "price", "ad"]
NEUTRAL_NAME = "giáo viên"
NEUTRAL_ID = "redacted"
REDACTED = "***"  # No letters, so it can never match a forbidden term again.

# ASCII command names that a folded name such as "Tân" would otherwise hit ("\tan").
_LATEX_COMMANDS = frozenset(
    "tan sin cos cot log ln lim min max pi mu nu xi phi chi psi tau rho eta vec hat bar div sum int"
    " text to le ge ne in quad cdot times sqrt frac".split()
)


class Hit(NamedTuple):
    start: int
    end: int
    kind: HitKind


def _invisible(char: str) -> bool:
    return unicodedata.category(char) in ("Mn", "Me", "Cf")


def fold(text: str) -> tuple[str, list[int]]:
    """Return the folded text and, for each folded character, its index in ``text``."""
    chars: list[str] = []
    index: list[int] = []
    for position, original in enumerate(text):
        for char in unicodedata.normalize("NFKD", original):
            if _invisible(char):
                continue
            for lowered in char.lower():
                if not _invisible(lowered):
                    chars.append("d" if lowered == "đ" else lowered)
                    index.append(position)
    return "".join(chars), index


def _rx(pattern: str) -> re.Pattern[str]:
    """Compile a folded pattern in which a plain space matches any word gap, ids included."""
    return re.compile(pattern.replace(" ", r"[\s_\-]+"))


def _spelled(word: str) -> str:
    """Match ``word`` even when letters are split by dots, spaces or dashes."""
    return r"[\s.\-_*·•|~']{0,3}".join(map(re.escape, word))


_SEP = r"(?:[\s.\-_/()·•]|\\[,;:!]){0,3}"
_MONEY = (
    r"(?:\d[\d.,]*|(?<![a-z])(?:mot|hai|ba|bon|nam|sau|bay|tam|chin|muoi|tram))\s*"
    r"(?:k(?!\s*[\\ω])|ka|nghin|ngan|trieu|tr|cu|xu|vnd)(?![a-z])"
)
_SOCIAL = "|".join(
    _spelled(word)
    for word in ("zalo", "facebook", "telegram", "tiktok", "youtube", "instagram", "messenger", "fanpage")
)

# Calls to action: a verb inviting viewers plus somewhere to go. Weak verbs also occur in
# lessons ("liên hệ", "nhân", "vào"), so they need a word that only means an online place.
_INVITE = (
    r"(?:ib|inbox|follow|fl|theo doi|like|sub|join|tham gia|add|ung ho|dang k[yi](?! hieu)|share|chia se)"
)
_WEAK_INVITE = r"(?:vao|ghe|bam|nhan|nhan tin|an|click|truy cap|lien he|ket noi|ket ban|quet|xem|tim|len|qua)"
_PLACE = r"(?:page|group|channel|server|discord|link|trang ca nhan|(?:nhom|kenh) (?:kin|chat|lop|hoc tap|cua (?:thay|co|lop|minh)))"
_GROUP = (
    r"(?:nhom(?! (?:hang|cac|so|nhan tu|thua so|[a-z\d])(?![a-z]))"
    r"|kenh(?! (?:song|truyen|dan)(?![a-z])))"
)

_COURSE = r"(?<![a-z])(?:khoa hoc|hoc phi|dang k[yi](?! hieu))(?![a-z])"
_PERCENT_OFF = r"giam (?:gia )?\d+\s*(?:%|phan tram)"

_RULES: tuple[tuple[HitKind, re.Pattern[str]], ...] = (
    # Phone numbers. A comma separates list items, so it only counts in the 4-3-3 grouping.
    ("contact", re.compile(
        rf"(?<!\d)(?<!\d[.,])(?:(?:\+{_SEP})?(?:00)?8{_SEP}4{_SEP}(?:\(?0\)?{_SEP})?|0{_SEP}|(?<![a-z])o{_SEP})"
        rf"(?:[35789](?:{_SEP}\d){{8}}|2(?:{_SEP}\d){{8,9}})(?!\d)"
    )),
    ("contact", re.compile(r"(?<!\d)0\d{2,3},\s?\d{3},\s?\d{3,4}(?!\d)")),
    ("contact", _rx(r"(?<![a-z])(?:sdt|so dien thoai|hotline|goi so(?= \d))(?![a-z])")),
    ("contact", re.compile(r"https?\s*:|(?<![a-z])www\s*\.|[\w.+\-]+\s*(?:@|\(at\)|\[at\])\s*\w{2,}|@\w{2,}")),
    ("contact", re.compile(
        r"[a-z0-9\-]\s?(?:\.|\(dot\)|(?<![a-z])cham(?![a-z]))\s?(?:com|vn|net|org|edu)(?![a-z])"
        r"|[a-z0-9\-]\.(?:me|ly|info|online|io|gl|link|page|shop|site|tv|app|xyz|gg|be)(?![a-z])"
    )),
    ("contact", re.compile(r"(?<![a-z])(?:gmail|yahoo|hotmail|outlook|icloud)(?![a-z])")),
    ("contact", re.compile(rf"(?<![a-z\\])(?:{_SOCIAL})")),
    # "FB" alone is a geometry segment, so it needs a handle or a page word after it.
    ("contact", re.compile(
        r"(?<![a-z\\])fb\s*(?:[:./]\s*[a-z][a-z.]{3,}|\s(?:thay|page|nhom|ca nhan|minh)(?![a-z]))"
    )),
    # 1800/1900 switchboards. "1900-1945" is a range of years unless someone is told to call it.
    ("contact", re.compile(rf"(?<![\d.,])1[89]00\s{{1,2}}(?:\d{{4}}|\d{{2}}{_SEP}\d{{2}}{_SEP}\d{{2}}|\d{{3}}{_SEP}\d{{3}})(?!\d)")),
    ("contact", _rx(rf"(?<![a-z])(?:lien he|goi|tong dai|call|alo)[\s:]+(?:\w+ ){{0,3}}1[89]00(?:{_SEP}\d){{4,6}}(?!\d)")),
    # Prices. A bare multi-digit "k" next to an operator is the integer k of a formula.
    ("price", re.compile(
        r"(?<![\d.,a-z=+\-*/^({\\])(?<![=+\-*/^]\s)[1-9]\d{1,3}\s?k(?![a-z0-9])(?!\s*[\\ω+*/^=_])"
    )),
    ("price", re.compile(r"\d\s*(?:trieu|tr)\s*\d+(?![\d.,]*\s*(?:nghin|ngan))(?![a-z])")),
    ("price", _rx(r"(?<![a-z])(?:mot|hai|ba|bon|nam|sau|bay|tam|chin|muoi) trieu (?:mot|hai|ba|tu|bon|ruoi|lam|sau|bay|tam|chin)(?![a-z])(?! (?:tram|muoi))")),
    ("price", _rx(rf"(?<![a-z])chi (?:con |co |voi )?{_MONEY}")),
    ("price", _rx(rf"{_COURSE}.*{_PERCENT_OFF}|{_PERCENT_OFF}.*{_COURSE}")),
    # Discount codes.
    ("ad", _rx(r"(?<![a-z])(?:voucher|coupon|ma (?:giam|uu dai|khuyen|code)|(?:nhap|dung|ap dung) (?:code|ma)(?![a-z])(?! (?:sat|tran|de)(?![a-z])))")),
    ("ad", re.compile(r"(?<![a-z])(?:ma|code)\s*:?\s*[a-z]{2,}\d{2,}(?![a-z0-9])")),
    # Advertising phrases.
    ("ad", _rx(rf"(?<![a-z\\]){_INVITE} (?:\w+ ){{0,3}}(?:{_PLACE}|{_GROUP})(?![a-z])")),
    ("ad", _rx(rf"(?<![a-z\\]){_WEAK_INVITE} (?:\w+ ){{0,3}}{_PLACE}(?![a-z])")),
    ("ad", _rx(r"(?<![a-z])(?:(?:ma|code) qr|qr code|quet (?:ma|qr|code)|ib (?:ngay|thay|minh|admin))(?![a-z])")),
    ("ad", _rx(
        r"(?<![a-z])(?:"
        r"dang k[yi](?! hieu) (?:\w+ ){0,3}(?:khoa|combo|kenh|hoc|goi|ngay|de|lop|tai|o)"
        r"|inbox|nhan tin (?:cho|vao|qua|page)|mua (?:ngay|sach|khoa|combo)|dat mua|chot don|giu (?:slot|cho (?:ngay|truoc|hoc|khoa))"
        r"|khoa (?:luyen|live|livestream|vip|online)|combo|uu dai|khuyen mai|quang cao|tai tro"
        r"|(?:bam|nhan|an) (?:chuong|like|theo doi)|like va|subscribe|theo doi trang"
        r"|link (?:\w+ ){0,2}(?:mo ta|bio|binh luan|comment)|lien he (?:ngay|page|admin)"
        r")(?![a-z])"
    )),
)
_COURSE_CONTEXT = _rx(r"(?<![a-z])(?:khoa|hoc phi|dang k[yi](?! hieu)|sale)(?![a-z])")
_COURSE_MONEY = re.compile(rf"{_MONEY}|\d{{1,3}}(?:[.,]\d{{3}})+")

_DIGIT_WORD = r"(?:\d+|khong|mot|hai|ba|bon|tu|nam|lam|nham|sau|bay|tam|chin|muoi|tram|linh|le)(?![a-z])"
_DIGIT_RUN = re.compile(rf"(?<![a-z\d]){_DIGIT_WORD}(?:[\s,.\-_]{{1,3}}{_DIGIT_WORD})+")
# Pipeline ids ("job_<16 hex>") can contain digit runs that look like phone numbers.
_HEX_ID = re.compile(r"(?<![a-z])[a-z]{2,8}_[0-9a-f]{16}(?![0-9a-z])")

# "x = 0.333333333" is a decimal, not "0.912345678" in a sentence: it needs a formula operand
# (one letter, digit or bracket) on the other side of an operator.
_DECIMAL = r"(?P<number>0\.\d+)(?![\d]|[.\-]\d|\s\d)"
_FORMULA_DECIMALS = (
    re.compile(
        r"(?:^\s*[=≈]|(?:[\d)}\]]|(?<![a-z])[a-z](?:_\{?[a-z\d]+\}?)?)\s*[=<>≈+\-*/]{1,2}|[a-z]\()\s*" + _DECIMAL
    ),
    re.compile(r"(?<![\d.,])" + _DECIMAL + r"(?=\s*[=<>≈+*/^]{1,2}\s*(?:[1-9]|[a-z](?![a-z])))"),
)


def _mask_lookalikes(folded: str) -> str:
    """Blank ids and decimals that only look like phone numbers, keeping every offset."""
    spans = [match.span() for match in _HEX_ID.finditer(folded)]
    spans += [match.span("number") for pattern in _FORMULA_DECIMALS for match in pattern.finditer(folded)]
    for start, end in spans:
        folded = folded[:start] + " " * (end - start) + folded[end:]
    return folded


def _spoken_phones(folded: str) -> Iterable[tuple[int, int]]:
    """Yield runs of eight or more dictated digits with at least one digit spelled as a word."""
    for run in _DIGIT_RUN.finditer(folded):
        tokens = re.findall(r"\d+|[a-z]+", run.group())
        digits = sum(len(t) if t.isdigit() else t not in ("muoi", "tram", "linh", "le") for t in tokens)
        if digits >= 8 and any(token.isalpha() for token in tokens):
            yield run.span()


def _strings(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _strings(key)
            yield from _strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _strings(item)


class Deidentifier:
    """Finds, replaces and audits identifying text for one set of forbidden terms."""

    def __init__(self, forbidden_terms: Iterable[str] = ()) -> None:
        words = {"".join(re.findall(r"[^\W_]", fold(term)[0])) for term in forbidden_terms}
        self._long_terms = sorted((w for w in words if len(w) >= 6), key=len, reverse=True)
        patterns = []
        for word in sorted(words - {""}, key=len, reverse=True):
            if len(word) >= 6:  # Long enough to be safe inside handles such as "@hocvoi<name>2k".
                patterns.append(_spelled(word))
            else:  # "a_n" is a formula, so two-letter terms only match unsplit.
                patterns.append(rf"(?<![a-z]){_spelled(word) if len(word) > 2 else re.escape(word)}(?![a-z])")
        self._names = (
            re.compile(rf"(?:(?<![a-z])(?:thay|co)\s+(?:giao\s+)?)?(?P<name>{'|'.join(patterns)})")
            if patterns
            else None
        )

    def find(self, text: str) -> list[Hit]:
        """Return every finding with its span in the original ``text``."""
        folded, index = fold(text)
        spans: list[tuple[int, int, HitKind]] = []
        if self._names is not None:
            for match in self._names.finditer(folded):
                name = match["name"]
                is_command = folded[: match.start("name")].endswith("\\") and name in _LATEX_COMMANDS
                if not is_command:
                    spans.append((*match.span(), "name"))

        masked = _mask_lookalikes(folded)
        for kind, pattern in _RULES:
            spans.extend((*match.span(), kind) for match in pattern.finditer(masked))
        spans.extend((*span, "contact") for span in _spoken_phones(masked))
        if _COURSE_CONTEXT.search(masked):
            spans.extend((*match.span(), "price") for match in _COURSE_MONEY.finditer(masked))

        hits = []
        for start, end, kind in spans:
            stop = index[end - 1] + 1
            while stop < len(text) and _invisible(text[stop]):
                stop += 1
            hits.append(Hit(index[start], stop, kind))
        return hits

    def _replace(self, text: str, kinds: frozenset[str], neutral: str) -> str:
        merged: list[list[int]] = []
        for start, end, kind in sorted(self.find(text)):
            if kind not in kinds:
                continue
            if merged and start < merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        for start, end in reversed(merged):
            text = text[:start] + neutral + text[end:]
        return text

    def scrub_names(self, value: Any) -> Any:
        """Replace names in every string, including dict keys, with a neutral word."""
        if isinstance(value, str):
            neutral = NEUTRAL_NAME if re.search(r"\s", value) else NEUTRAL_ID
            return self._replace(value, frozenset({"name"}), neutral)
        if isinstance(value, dict):
            return {self.scrub_names(k): self.scrub_names(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self.scrub_names(item) for item in value]
        return value

    def redact(self, value: Any) -> Any:
        """Blank out every finding, for audit records that must not leak what they rejected."""
        if isinstance(value, str):
            return self._replace(value, frozenset({"name", "contact", "price", "ad"}), REDACTED)
        if isinstance(value, dict):
            return {self.redact(k): self.redact(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self.redact(item) for item in value]
        if isinstance(value, int) and abs(value) >= 10**8:  # A phone number stored as an integer.
            return REDACTED
        return value

    def leaks(self, value: Any) -> set[str]:
        """Return the kinds of findings left anywhere in ``value``; empty means clean."""
        strings = list(_strings(value))
        kinds: set[str] = {hit.kind for text in strings for hit in self.find(text)}
        # A long name split over neighbouring fields only shows up once they are joined.
        joined = "".join(re.findall(r"[^\W_]", fold(" ".join(strings))[0]))
        if any(term in joined for term in self._long_terms):
            kinds.add("name")
        return kinds
