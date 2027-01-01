"""The livestream host's glance at chat: rule-only social detection, pacing, phrasing and the outcome ledger.

No LLM and no math here. `StreamHarness` decides when to glance and plays the line.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

_LOGGER = logging.getLogger(__name__)

# ------------------------------------------------------------------ detection
# Accented text: "từ từ" (slowly) must never read as "tự tử".
_WELLBEING_ACCENTED_RE = re.compile(
    r"tự\s*(?:tử|sát|vẫn|hại)|tự\s*làm\s*(?:mình\s*)?đau|rạch\s*tay|kết\s*liễu|"
    r"(?:không|ko|chẳng|hết)\s*(?:còn\s*)?(?:muốn|thiết)\s*sống|chán\s*sống|sống\s*(?:để\s*)?làm\s*gì|"
    r"muốn\s*biến\s*mất\s*(?:mãi|khỏi)|muốn\s*chết\s*(?:quách|cho\s*xong|cho\s*rồi|đi\s*cho)|"
    r"(?<!khó )(?<!làm )\b(?:em|mình|tôi|tớ|con)\s+(?:thật sự\s+|thực sự\s+|chỉ\s+|đang\s+)?muốn\s+(?:được\s+)?chết\b(?!\s*(?:đi được|cười))"
)
_WELLBEING_PLAIN_RE = re.compile(
    r"\btu sat\b|\b(?:y )?dinh tu tu\b|\brach tay\b|\b(?:khong|ko|k|het) (?:con )?(?:muon|thiet) song\b|\bchan song\b|"
    r"\bsong (?:de )?lam gi\b|\bmuon chet (?:quach|cho xong|cho roi|di cho)\b|"
    r"(?<!kho )(?<!lam )\b(?:em|minh) (?:that su |chi |dang )?muon chet\b(?! (?:di duoc|cuoi))"
)


def is_wellbeing_risk(accented: str, plain: str) -> bool:
    """`accented` / `plain`: normalized lowercase text with and without diacritics."""
    if _WELLBEING_ACCENTED_RE.search(accented) or _WELLBEING_PLAIN_RE.search(plain):
        return True
    # Typed without diacritics "muon tu tu" is ambiguous; only the studio sees the alert, so lean to caution.
    return accented == plain and re.search(r"\bmuon tu tu\b(?! (?:thoi|chut|ti|hoc|giang|lam))", plain) is not None


_FILLER = frozenset(
    "thay co oi a ah da vang em minh ban qua luon nha nhe voi vay the ad nhi ghe lam di u uh huhu hic hu ạ".split()
)
_IS_AI_RE = re.compile(
    r"\b(?:thay|co|ban|day|ad)\b.{0,12}?\b(?:la|phai)(?: la)? (?:ai|bot|robot|may|nguoi that|tri tue nhan tao)\b|"
    r"\b(?:ai|bot|robot|may) (?:hay|ha) (?:la )?nguoi\b|\bnguoi that (?:khong|ko|k|a|ha)\b"
)
_MATERIAL_RE = re.compile(
    r"\b(?:xin|gui|cho (?:em|minh)(?: xin)?|co)\b.{0,20}?\b(?:tai lieu|file|slide|de cuong|link)\b|"
    r"^(?:thay oi |co oi )?(?:tai lieu|lich (?:hoc|live))\b|\b(?:bao gio|khi nao|hom nao|may gio)\b.{0,15}?\b(?:live|hoc tiep)\b|"
    r"\blich (?:hoc|live)\b"
)
# The rest must be the whole message once fillers are dropped: anything extra is a real question.
_SOCIAL_RULES: tuple[tuple[str, re.Pattern[str], re.Pattern[str]], ...] = tuple(
    (kind, re.compile(rf"(?:(?:{words})(?: |$))+"), re.compile(rf"\b(?:{core})\b"))
    for kind, words, core in (
        ("audio", "mat|khong|ko|k|nghe|thay|duoc|gi|co|tieng|am|thanh|man|hinh|bi|mo|den|giat|lag|dung|roi|sao|het|ro",
         "mat (?:tieng|am|hinh)|(?:khong|ko|k) (?:nghe|co tieng)|nghe (?:khong|ko|k) ro|hinh (?:bi )?(?:mo|den|giat|lag|dung)|lag|giat"),
        ("slow", "noi|giang|doc|cham|lai|chut|duoc|khong|ko|k|xin|cho|bai|doan|phan|nay|do|xiu|ti|mot|1|hon|nhanh",
         "(?:noi|giang|doc) (?:cham|lai)|cham (?:lai|thoi|hon|chut)|nhanh"),
        ("confused", "bai|cho|doan|phan|nay|do|kho|hieu|khong|ko|k|chua|chang|roi|nao|mo ho|nham|lu|theo|kip|gi|het|chut|that|mu tit",
         "(?:khong|ko|k|chua|chang) (?:hieu|kip|theo kip)|kho|roi nao|mu tit|mo ho"),
        ("greeting", "xin|chao|hello|hi|helo|alo|buoi|toi|sang|chieu|ca|lop|moi|nguoi|vua|vao|diem|danh|roi",
         "chao|hello|hi|helo|alo|vao|diem danh"),
        ("thanks", "cam|on|camon|thank|thanks|you|tks|hay|de|hieu|giang|bai|nay|tuyet|voi|dinh|roi|that|nhieu",
         "cam on|camon|thank|thanks|tks|hay|de hieu|tuyet|dinh"),
        ("ping", "tra|loi|rep|doc|cmt|comment|binh|luan|cua|cau|hoi|duoc|khong|ko",
         "tra loi|rep|doc (?:cmt|comment|binh luan)"),
    )
)


def classify_social(plain: str) -> Optional[str]:
    """Social kind of a normalized, deaccented, lowercase message, or None."""
    text = " ".join(re.sub(r"[^\w\s=+*/^<>-]", " ", plain).split())
    if not text or len(text.split()) > 12 or re.search(r"[=+*/^<>]|\d{2,}|\d\s*[xym]\b", text):
        return None
    if _IS_AI_RE.search(text):
        return "is_ai"
    if _MATERIAL_RE.search(text):
        return "material"
    core = " ".join(w for w in text.split() if w not in _FILLER)
    for kind, whole, needed in _SOCIAL_RULES:
        if whole.fullmatch(core) and needed.search(core):
            return kind
    return None


# ------------------------------------------------------------------ phrasing
# `{who}` is always a subject ("bạn An", "có bạn"); the host calls itself "thầy", as the lesson does.
TEMPLATES: dict[str, tuple[str, ...]] = {
    "greeting": (
        "Thầy thấy {who} vừa vào lớp, chào em nhé, mình học tiếp luôn.",
        "{Who} mới vào đúng không, thầy chào nha, cứ nghe tiếp là bắt nhịp được.",
        "Thầy thấy {who} chào rồi đây, ngồi xuống học cùng cả lớp nhé.",
        "{Who} vào rồi à, chào em, chỗ nào chưa rõ thì nhắn thầy.",
    ),
    "thanks": (
        "{Who} khen làm thầy vui ghê, cảm ơn em, mình giữ nhịp này nhé.",
        "Thầy cảm ơn nha, {who} thấy dễ theo là thầy yên tâm rồi.",
        "{Who} nói vậy thầy có thêm động lực, cảm ơn em.",
        "Thầy đọc được lời của {who} rồi, cảm ơn em, học tiếp nào.",
    ),
    "confused": (
        "{Who} thấy khó thì không sao đâu, mình chốt lại ý này: {point}",
        "Thầy thấy {who} đang vướng, nhắc lại nhé: {point}",
        "{Who} chưa theo kịp à, giữ lấy một ý chính thôi: {point}",
        "Chỗ này dễ rối thật, {who} nhớ giúp thầy: {point}",
    ),
    "confused_early": (
        "{Who} thấy khó thì cứ bình tĩnh đọc lại đề, lát mình đi từng bước.",
        "Thầy thấy {who} đang rối, chưa sao đâu, phần giải thầy sẽ đi từng bước.",
        "{Who} chưa hiểu cũng không sao, em gạch ý đề cho trước đã nhé.",
        "Đừng nản nha, {who} đọc kỹ đề thêm lần nữa, thầy sẽ gỡ sau.",
    ),
    "slow": (
        "{Who} muốn chậm lại, được, thầy nhắc lại ý chính: {point}",
        "Thầy nghe {who} rồi, mình đi lại một nhịp: {point}",
        "{Who} cần nghe lại đúng không, ý vừa rồi là: {point}",
        "Chậm một chút cho {who} nhé: {point}",
    ),
    "slow_early": (
        "{Who} muốn chậm lại, được, phần giải thầy sẽ đi từng bước một.",
        "Thầy nghe {who} rồi, đề vẫn trên bảng, em cứ đọc thong thả.",
        "{Who} yên tâm, lúc giải thầy sẽ nói rõ từng bước.",
        "Được nha, {who} nhìn đề trên bảng, mình không bỏ qua bước nào đâu.",
    ),
    "audio": (
        "Mấy bạn báo tiếng hoặc hình có vấn đề, thầy đã báo studio kiểm tra rồi nha.",
        "Thầy thấy nhiều bạn kêu mất tiếng hay mờ hình, studio đang được báo để xem lại.",
        "Đường truyền có vẻ trục trặc với vài bạn, thầy đã nhắn studio, em thử tải lại trang nhé.",
        "Bạn nào bị mất tiếng, mờ hình thì thầy đã báo studio, phần chữ vẫn có trên bảng nha.",
    ),
    "is_ai": (
        "{Who} hỏi thật thì thầy trả lời thật: thầy là trợ giảng AI, không phải người.",
        "Thầy là trợ giảng AI nha, {who} tò mò cũng phải thôi.",
        "Không giấu gì {who}, thầy là trợ giảng AI, còn câu khó sẽ có anh chị mentor là người thật xem.",
        "{Who} ơi, thầy là trợ giảng AI, bước giải trên bảng đã được máy kiểm tra trước.",
    ),
    "material": (
        "{Who} hỏi tài liệu, lịch học: thầy chưa dám nói chắc, thầy ghi lại cho mentor, còn sau buổi sẽ có tổng kết.",
        "Chuyện tài liệu với lịch thầy không đoán bừa, câu của {who} thầy chuyển mentor rồi, sau buổi có tổng kết nhé.",
        "Thầy ghi câu của {who} gửi mentor trả lời cho chính xác, cuối buổi mình vẫn có phần tổng kết.",
        "{Who} chờ mentor báo lại nhé, thầy đã lưu câu hỏi, điều chắc chắn là có tổng kết sau buổi.",
    ),
    "ping": (
        "Thầy thấy {who} gọi rồi, em nhắn rõ câu hỏi, đang vướng bước mấy để thầy gỡ đúng chỗ nhé.",
        "{Who} ơi thầy đây, em viết câu hỏi cụ thể giúp thầy nhé.",
        "Thầy đọc được rồi, {who} hỏi thẳng chỗ chưa rõ đi, kèm số bước càng tốt.",
        "{Who} đừng ngại, cứ gõ câu hỏi ra, thầy đọc được sẽ trả lời.",
    ),
    "step": (
        "{Who} hỏi chỗ này đúng không: {point}",
        "Thầy thấy {who} hỏi vì sao, ý chính là: {point}",
        "{Who} thắc mắc bước đó, thầy nói gọn nhé: {point}",
        "Trả lời nhanh cho {who} luôn: {point}",
    ),
    "again": (  # the question was explained on air a moment ago
        "{Who} hỏi lại câu thầy vừa giải thích rồi, em xem lại {point}",
        "Thầy thấy {who} hỏi, câu này mình vừa nói xong, em xem lại {point}",
        "{Who} vào sau đúng không, ý này thầy vừa giảng, em xem lại {point}",
        "Câu này thầy vừa trả lời rồi nha, {who} xem lại giúp thầy {point}",
    ),
    "hold": (
        "{Who} hỏi đáp án, thầy chưa bật mí đâu, hết giờ mình chốt nhé.",
        "Thầy thấy {who} muốn dò đáp án, cứ giữ lựa chọn đó, lát mình chốt chung.",
        "{Who} chờ thầy chút, khóa bình chọn xong mình cùng kiểm tra nha.",
        "Câu của {who} thầy để dành, hết giờ mình nói một lượt cho công bằng.",
    ),
}

MAX_POINT_CHARS = 130
GLANCE_GAP_MS = 30_000
GLANCES_PER_PROBLEM = 3
FRESH_MS = 60_000
SAME_USER_MS = 180_000
AUDIO_REPORTERS_ON_AIR = 3
_PRIORITY = {"question": 0, "confused": 1, "slow": 1}
_GROUP_SIZE = {"greeting": 3, "question": 1}


def short_point(key_point: str) -> str:
    """First sentence of an already verified `key_point`; empty when it is too long to say in passing."""
    first = re.split(r"(?<=[.!?])\s+", key_point.strip())[0]
    if not first or len(first) > MAX_POINT_CHARS:
        return ""
    return first if first[-1] in ".!?" else first + "."


def _who(names: Sequence[Optional[str]]) -> str:
    # A nickname can carry an answer ("chọn B"): such a name is never read out.
    said = list(dict.fromkeys(
        f"bạn {n}" for n in names if n and not re.search(r"đáp án|dap an|chọn|chon|=|\d{3}", n, re.IGNORECASE)
    ))
    if not said:
        return "có bạn"
    return said[0] if len(said) == 1 else ", ".join(said[:-1]) + " và " + said[-1]


@dataclass(frozen=True)
class Candidate:
    comment_id: str
    user_id: str
    kind: str  # a social kind, or "question"
    name: Optional[str]
    text: str
    at_ms: int


class ChatHost:
    """Fresh comments, pacing, and the ledger: every picked comment ends in exactly one outcome."""

    def __init__(self) -> None:
        self._waiting: list[Candidate] = []
        self._audio: dict[str, int] = {}
        self._picked_users: dict[str, int] = {}
        self._said: Counter[str] = Counter()
        self._glances: Counter[int] = Counter()
        self._last_end_ms: Optional[int] = None
        self._open: set[str] = set()
        self.outcomes: dict[str, str] = {}

    # ------------------------------------------------------------------ intake & selection
    def offer(self, candidate: Candidate) -> bool:
        """Queue a comment. True when it is the first audio/video complaint of a minute (tell the studio)."""
        self._waiting.append(candidate)
        if candidate.kind != "audio":
            return False
        self._audio = {u: t for u, t in self._audio.items() if candidate.at_ms - t <= FRESH_MS}
        first = not self._audio
        self._audio[candidate.user_id] = candidate.at_ms
        return first

    def ready(self, now_ms: int, problem_index: int) -> bool:
        gap_ok = self._last_end_ms is None or now_ms - self._last_end_ms >= GLANCE_GAP_MS
        return gap_ok and self._glances[problem_index] < GLANCES_PER_PROBLEM

    def select(self, now_ms: int, eligible: Callable[[Candidate], bool]) -> list[Candidate]:
        """The comments to answer in one turn: one kind, most useful first. Older than a minute = missed."""
        self._waiting = [c for c in self._waiting if now_ms - c.at_ms <= FRESH_MS and c.comment_id not in self.outcomes]
        audio_users = {c.user_id for c in self._waiting if c.kind == "audio"}
        pool = [
            c for c in self._waiting
            if (c.kind != "audio" or len(audio_users) >= AUDIO_REPORTERS_ON_AIR) and eligible(c)
        ]
        recent = lambda c: now_ms - self._picked_users.get(c.user_id, -SAME_USER_MS) < SAME_USER_MS  # noqa: E731
        pool = [c for c in pool if not recent(c)] or pool
        if not pool:
            return []
        top = min(pool, key=lambda c: (_PRIORITY.get(c.kind, 2), c.at_ms))
        size = len(pool) if top.kind == "audio" else _GROUP_SIZE.get(top.kind, 2)
        return ([top] + [c for c in pool if c.kind == top.kind and c is not top])[:size]

    def drop(self, batch: Sequence[Candidate]) -> None:
        """Looked at but not taken (not picked): the QA window may still answer it."""
        self._waiting = [c for c in self._waiting if c not in batch]

    def spoke(self, batch: Sequence[Candidate], now_ms: int, problem_index: int) -> None:
        self.drop(batch)
        self._last_end_ms = now_ms
        self._glances[problem_index] += 1
        for c in batch:
            self._picked_users[c.user_id] = now_ms

    def line(self, kind: str, names: Sequence[Optional[str]], key_point: str = "") -> str:
        point = short_point(key_point)
        if kind in ("confused", "slow") and not point:
            kind += "_early"
        options = TEMPLATES[kind]
        template = options[self._said[kind] % len(options)]
        self._said[kind] += 1
        who = _who(names)
        return template.format(who=who, Who=who[0].upper() + who[1:], point=point)

    # ------------------------------------------------------------------ ledger
    def pick(self, comment_ids: Sequence[str]) -> None:
        self._open.update(i for i in comment_ids if i not in self.outcomes)

    def resolve(self, comment_ids: Sequence[str], outcome: str, reason: str = "") -> None:
        """`outcome` is answered | deferred | cancelled. The first outcome of a picked comment wins."""
        for comment_id in comment_ids:
            if comment_id not in self._open:
                continue
            self._open.discard(comment_id)
            self.outcomes[comment_id] = outcome
            if outcome == "cancelled":
                _LOGGER.info("chat comment %s cancelled: %s", comment_id, reason)

    def finalize(self) -> None:
        self.resolve(list(self._open), "cancelled", "session_ended")

    def counts(self) -> dict[str, int]:
        done = Counter(self.outcomes.values())
        return {
            "chat_read": len(self.outcomes) + len(self._open),
            "chat_answered": done["answered"],
            "chat_deferred": done["deferred"],
            "chat_cancelled": done["cancelled"],
        }
