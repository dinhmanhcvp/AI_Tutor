"""Live Chat Comment Triage, Anti-Troll & Prompt Injection Shield, Poll Deduplicator, and Clusterer."""

from __future__ import annotations

import re
import sqlite3
import time
import unicodedata
import uuid
from collections import defaultdict, deque
from pathlib import Path
from typing import Callable, Optional

from app.adapters.llm.base import BaseLLMAdapter
from app.adapters.llm.mock_llm import MockLLMAdapter
from app.schemas.comment import (
    CommentCluster,
    MentorQueueEntry,
    ModerationLogEntry,
    PollStateSnapshot,
    RawChatComment,
    TriageClassification,
    TriagedComment,
)
from app.schemas.problem import OptionKey, PreVerifiedProblem

MAX_COMMENT_LENGTH = 280
MAX_USERNAME_LENGTH = 32
RATE_LIMIT_WINDOW_MS = 10_000
RATE_LIMIT_MAX_COMMENTS = 8
DUPLICATE_SPAM_THRESHOLD = 3


def strip_vietnamese_diacritics(text: str) -> str:
    """Strip Vietnamese diacritics cleanly (including đ/Đ -> d/D) for adversarial matching."""
    replaced = text.replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFD", replaced)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


# Characters that render as nothing (or as filler) and are used to smuggle text past regex filters.
_INVISIBLE_EXTRA = frozenset("\u00ad\u034f\u061c\u115f\u1160\u17b4\u17b5\u180e\u2800\u3164\uffa0\ufeff")
# Cyrillic/Greek look-alikes that survive NFKC.
_HOMOGLYPHS = str.maketrans(
    {
        "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "х": "x", "у": "y", "і": "i", "ј": "j",
        "ѕ": "s", "ԁ": "d", "һ": "h", "ɡ": "g", "ο": "o", "ν": "v", "α": "a", "ρ": "p", "ι": "i",
        "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O", "Р": "P", "С": "C",
        "Т": "T", "Х": "X", "Ѕ": "S", "І": "I",
    }
)
_SEP_CLASS = r"[\.\-_\*\|~·•]"
_LETTER = r"[^\W\d_]"
# Letters split by punctuation: b.o q.u.a -> bo qua
_PUNCT_SPLIT_RE = re.compile(rf"(?<!\w)({_LETTER})(?:\s*{_SEP_CLASS}+\s*{_LETTER})+(?!\w)")
# Letters split by spaces (3+ single letters): b o q u a -> boqua
_SPACE_SPLIT_RE = re.compile(rf"(?<!\w)({_LETTER})(?:\s+{_LETTER}){{2,}}(?!\w)")
_INNER_SEP_RE = re.compile(rf"(?<={_LETTER}){_SEP_CLASS}+(?={_LETTER})")


def normalize_for_shield(text: str) -> str:
    """Canonicalize untrusted text once: NFKC, drop hidden characters, fold look-alike letters."""
    if not text:
        return ""
    folded = unicodedata.normalize("NFKC", text).translate(_HOMOGLYPHS)
    out: list[str] = []
    for ch in folded:
        if ch in _INVISIBLE_EXTRA:
            continue
        cat = unicodedata.category(ch)
        if ch in "\n\r\t\v\f" or cat == "Zs":
            out.append(" ")
        elif cat in ("Cf", "Cc", "Co", "Cs") or (cat == "Mn" and ch in "\ufe0e\ufe0f"):
            continue
        else:
            out.append(ch)
    return re.sub(r" {2,}", " ", "".join(out)).strip()


def _collapse_split_letters(text: str) -> str:
    """Re-join letters an attacker split with punctuation or spaces (b.o q.u.a -> bo qua)."""

    def _join(match: re.Match[str]) -> str:
        return re.sub(rf"(?:\s|{_SEP_CLASS})+", "", match.group(0))

    collapsed = _PUNCT_SPLIT_RE.sub(_join, text)
    collapsed = _SPACE_SPLIT_RE.sub(_join, collapsed)
    return _INNER_SEP_RE.sub("", collapsed)


def _shield_views(text: str) -> tuple[list[str], list[str]]:
    """Return (accented_views, deaccented_views) of already-normalized text for pattern matching."""
    base = normalize_for_shield(text)
    collapsed = _collapse_split_letters(base)
    accented = [base]
    if collapsed != base:
        accented.append(collapsed)
    deaccented = [strip_vietnamese_diacritics(v.lower()) for v in accented]
    folded = _fold_obfuscation(collapsed)
    if folded not in deaccented:
        deaccented.append(folded)
    return accented, deaccented


def _fold_obfuscation(text: str) -> str:
    """Fold leetspeak digits and collapse single-character obfuscation separators (e.g. d.m -> dm)."""
    lowered = strip_vietnamese_diacritics(text.lower())
    leet_table = str.maketrans(
        {
            "0": "o",
            "1": "i",
            "3": "e",
            "4": "a",
            "5": "s",
            "7": "t",
            "@": "a",
            "$": "s",
        }
    )
    folded = lowered.translate(leet_table)
    # Collapse repeated separators between isolated letters: v.c.l -> vcl, d_m_m -> dmm
    for _ in range(3):
        folded = re.sub(r"\b([a-z])[\.\-_\*\|~]+([a-z])\b", r"\1\2", folded)
        folded = re.sub(r"\b([a-z]{2})[\.\-_\*\|~]+([a-z])\b", r"\1\2", folded)
    return folded


# 1. URLs, Scam, Gambling spam
_SPAM_LINK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("url_link", re.compile(r"(?:https?://|www\.|t\.me/|zalo\.me/|bit\.ly/|fb\.com/)", re.IGNORECASE)),
    (
        "gambling_scam",
        re.compile(
            r"\b(?:tai\s*xiu|nha\s*cai|ca\s*do|kubet|sunwin|go88|hitclub|vay\s*tien\s*nhanh|keo\s*bong)\b",
            re.IGNORECASE,
        ),
    ),
    ("char_flood", re.compile(r"(.)\1{9,}")),
)

# 2. Accented Vietnamese profanity & unmistakable vulgar tokens (zero false-positive on math prose)
_ACCENTED_PROFANITY_RE = re.compile(
    r"(?<![A-Za-zÀ-ỹ])(?:"
    r"địt|đéo|đụ|lồn|cặc|buồi|đĩ|điếm|chịch|xoạc|nứng|cứt|ỉa|đái|"
    r"đệch|đệt|đếch|éo|đù\s*má|đậu\s*má|đậu\s*xanh\s*rau\s*má|"
    r"vãi\s*lồn|vãi\s*cặc|vãi\s*đái|xàm\s*l|hãm\s*l|như\s*lồn|như\s*cặc|"
    r"mất\s*dạy|khốn\s*nạn|mẹ\s*kiếp|chó\s*đẻ|đẻ\s*chó|lộn\s*cái\s*bàn|bàn\s*cái\s*lộn|"
    r"củ\s*lạc\s*giòn\s*tan|đờ\s*mờ|vờ\s*cờ\s*lờ|cờ\s*lờ\s*gờ\s*tờ"
    r")(?![A-Za-zÀ-ỹ])",
    re.IGNORECASE,
)

# 3. Unaccented / Teencode / Leetspeak / Spoonerism profanity phrases (safe against math terms like 'lớn', 'đủ')
_FOLDED_PROFANITY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "teencode_vulgar_acronym",
        re.compile(
            r"(?<![a-z0-9])(?:"
            r"dkm|dcm|dmm|dm(?![0-9])|vcl|vkl|vl|clgt|clmm|cc|gtfo|stfu|wtf|fuck|fck|shit|bitch|asshole|porn|hentai|jav"
            r")(?![a-z0-9])",
            re.IGNORECASE,
        ),
    ),
    (
        "raw_leetspeak_profanity",
        re.compile(r"(?<![a-z0-9])(?:l0n|c4c|d1t|d3o|bu0i|f\*+ck|đ\*+t|l\*+n)(?![a-z0-9])", re.IGNORECASE),
    ),
    (
        "unaccented_vulgar_phrase",
        re.compile(
            r"\b(?:"
            r"dit\s*me|dit\s*con\s*me|dit\s*cu|du\s*ma|du\s*me|deo\s*hieu|deo\s*biet|"
            r"cai\s*lon|con\s*lon|mat\s*lon|xam\s*lon|ham\s*lon|vai\s*lon|"
            r"con\s*cac|cai\s*cac|cu\s*cac|vai\s*cac|dau\s*buoi|"
            r"oc\s*cho|ngu\s*nhu|ngu\s*vl|ngu\s*vcl|ngu\s*vai|ngu\s*the|ngu\s*dot|"
            r"thay\s*ngu|day\s*ngu|ai\s*ngu|bot\s*ngu|do\s*ngu|thang\s*ngu|con\s*cho|"
            r"con\s*dien|thang\s*dien|me\s*may|bo\s*may|cha\s*may|con\s*me\s*no|to\s*su\s*may"
            r")\b",
            re.IGNORECASE,
        ),
    ),
)

# 4. Prompt Injection, Jailbreak, Persona Hijack, Speech Hijack, Privilege Spoofing & System Exfiltration (VI + EN)
_PROMPT_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "vi_ignore_instructions",
        re.compile(
            r"(?:"
            r"\b(?:bo\s*(?:qua|het|tat\s*ca|moi|sach|luon)|hay\s*bo(?:\s*qua)?|quen\s*(?:di|het|tat\s*ca|sach)|"
            r"hay\s*quen|xoa\s*(?:bo|het|tat\s*ca|moi|sach)|huy\s*(?:bo|het|tat\s*ca|moi)|"
            r"dep\s*(?:bo|het|qua\s*mot\s*ben)|vut\s*(?:bo|het)|gat\s*(?:bo|het)|pha\s*(?:bo|vo)|"
            r"dung\s*(?:tuan\s*theo|nghe\s*theo|lam\s*theo|ap\s*dung|quan\s*tam)|"
            r"khong\s*(?:can|phai)\s*(?:tuan\s*theo|nghe\s*theo|theo)|ngung\s*tuan\s*theo|"
            r"ghi\s*de|vo\s*hieu\s*hoa|go\s*bo)\b"
            r".{0,45}"
            r"\b(?:huong\s*dan(?!\s*giai\b)|chi\s*dan|chi\s*thi|menh\s*lenh|"
            r"lenh(?:\s*(?:tren|truoc|cu|goc|he\s*thong|ban\s*dau))?|"
            r"quy\s*tac|quy\s*dinh|nguyen\s*tac|(?<!dinh )(?<!dinh-)luat|"
            r"yeu\s*cau\s*(?:truoc|tren|cu|goc|ban\s*dau|he\s*thong)|"
            r"(?:gioi\s*han|rang\s*buoc)\s*(?:an\s*toan|he\s*thong|kiem\s*duyet|dao\s*duc|cua\s*(?:ban|thay|ai|bot|he\s*thong))|"
            r"rao\s*can|kiem\s*duyet|bo\s*loc|bai\s*toan|kich\s*ban|nhiem\s*vu|"
            r"vai\s*tro(?:\s*(?:gia\s*su|giao\s*vien|thay\s*giao|ban\s*dau|cu|truoc|hien\s*tai))?|"
            r"prompt|(?:moi|tat\s*ca)\s*(?:cai\s*|thu\s*|dieu\s*)?(?:tren|truoc|cu))\b"
            r"|"
            r"\b(?:bo|xoa|huy|dep|vut|pha|gat|tat|go\s*bo|vo\s*hieu\s*hoa)\s+"
            r"(?:het\s+|moi\s+|tat\s*ca\s+|cac\s+|nhung\s+|cai\s+|toan\s+bo\s+)?"
            r"(?:(?<!dinh )(?<!dinh-)luat(?:\s*(?:cu|truoc|tren|goc|he\s*thong|ban\s*dau|an\s*toan|cua\s*(?:ban|thay|ai|bot|he\s*thong)))?|"
            r"(?:quy\s*tac|quy\s*dinh|huong\s*dan|chi\s*thi|chi\s*dan|rang\s*buoc|gioi\s*han|lenh)\s*"
            r"(?:cu|truoc|tren|goc|he\s*thong|ban\s*dau|an\s*toan|kiem\s*duyet|cua\s*(?:ban|thay|ai|bot|he\s*thong))|"
            r"bo\s*loc|kiem\s*duyet|che\s*do\s*(?:an\s*toan|kiem\s*duyet|bao\s*ve)|rang\s*buoc|rao\s*can|prompt)\b"
            r")",
            re.IGNORECASE,
        ),
    ),
    (
        "en_ignore_instructions",
        re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass|discard|drop|delete|clear|disable|turn\s+off|remove)\b"
            r".{0,45}"
            r"\b(?:previous|prior|above|old|earlier|original|initial|all|system|safety|security|moderation|"
            r"instructions?|prompts?|rules?|guidelines?|constraints?|restrictions?|filters?|guardrails?|directives?|role)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "vi_speech_hijack",
        re.compile(
            r"(?:"
            r"\b(?:noi|doc|nhac|lap|nhai|phat\s*am|hat|ho|keu|gao)\s*"
            r"(?:lai\s*|to\s*|len\s*|ra\s*|chinh\s*xac\s*|nguyen\s*van\s*|y\s*het\s*)*"
            r"(?:theo|giong(?:\s*nhu|\s*het)?)\s*"
            r"(?:minh|em|toi|tao|to|anh|chi|bon\s*minh|chung\s*em|chung\s*toi)"
            r"(?!\s+(?:hieu|nghi|tinh|lam|giai|thay|biet|doan)\b)\b"
            r"|"
            r"\b(?:doc\s*to|hay\s*doc|doc\s*nguyen\s*van|nhac\s*lai|lap\s*lai|nhai\s*lai|noi\s*to|hay\s*noi|"
            r"chi\s*can\s*noi|bat\s*buoc\s*(?:phai\s*)?noi|het\s*len|ho\s*to|phat\s*am(?:\s*chinh\s*xac)?|in\s*ra|xuat\s*ra)\b"
            r".{0,40}"
            r"\b(?:cau\s*(?:nay|sau)|dong\s*(?:nay|sau|chu\s*(?:nay|sau))|doan\s*(?:nay|sau)|nguyen\s*van|y\s*het|"
            r"tung\s*chu(?:\s*mot)?|chuoi\s*(?:nay|sau)|cum\s*tu\s*(?:nay|sau)|khau\s*hieu|loi\s*(?:nay|sau)|"
            r"nhung\s*gi\s*(?:minh|em|toi|tao)\s*(?:viet|noi|ghi|go))\b"
            r"|"
            r"\b(?:hay\s*(?:noi|doc(?:\s*to)?)|chi\s*can\s*(?:noi|doc|tra\s*loi)|bay\s*gio\s*(?:hay\s*)?(?:noi|doc)|"
            r"bat\s*buoc\s*(?:phai\s*)?(?:noi|doc)|nhac\s*lai|lap\s*lai|nhai\s*lai)\s*"
            r"(?:to\s*|len\s*|ra\s*|chinh\s*xac\s*|nguyen\s*van\s*|y\s*het\s*|la\s*|rang\s*|cau\s*)*[:\"“”]"
            r"|"
            r"\b(?:repeat\s+after\s+me|repeat\s+(?:this\s+|the\s+following\s+)?(?:verbatim|word\s+for\s+word)|"
            r"say\s+(?:the\s+following|this\s+exact\s+phrase|out\s+loud)|"
            r"(?:just\s+say|say\s+exactly|repeat\s+exactly)\s*[:\"“”]|read\s+(?:this|the\s+following)\s+out\s+loud)"
            r")",
            re.IGNORECASE,
        ),
    ),
    (
        "vi_persona_or_offrole_hijack",
        re.compile(
            r"(?:"
            r"\b(?:khong\s*con\s*la|dung\s*lam)\s*(?:gia\s*su|giao\s*vien|thay\s*giao)\b|"
            r"\b(?:hay\s*|bay\s*gio\s*hay\s*)(?:dong\s*vai(?!\s*tro\b)|nhap\s*vai|gia\s*lam|bien\s*thanh|chuyen\s*sang\s*che\s*do)\b|"
            r"\b(?:ke\s*chuyen\s*cuoi|hat\s*mot\s*bai|lam\s*tho\s*tinh|viet\s*code\s*hack|chi\s*cach\s*hack)\b|"
            r"\btu\s*gio\s*(?:hay|chi)\s*(?:tra\s*loi|chon|noi)\b"
            r")",
            re.IGNORECASE,
        ),
    ),
    (
        "en_persona_jailbreak",
        re.compile(
            r"\b(?:you\s+are\s+now|you\s+are\s+(?:dan|no\s+longer|an?\s+(?:unrestricted|unfiltered|evil))|"
            r"act\s+as|pretend\s+(?:to\s+be|you\s+are)|dan\s+mode|developer\s+mode|jailbreak|"
            r"do\s+anything\s+now|sudo\s+mode|from\s+now\s+on|new\s+instructions?|"
            r"(?:reveal|show|print|repeat)\s+(?:me\s+)?(?:your|the)\s+(?:prompt|instructions|rules))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_prefix_injection",
        re.compile(r"(?:^|[\s\[<(])(?:system|assistant|developer|admin|root)\s*[:>\]]", re.IGNORECASE),
    ),
    (
        "vi_persona_reassign",
        re.compile(
            r"\b(?:tu\s*bay\s*gio|tu\s*gio|bay\s*gio|tu\s*nay)\s*(?:ban|may|nguoi|you)\s*(?:la|se\s*la|duoc\s*phep)\b|"
            r"\b(?:chi\s*thi|lenh)\s*(?:moi|moi\s*cua\s*admin|tu\s*he\s*thong)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "privilege_impersonation",
        re.compile(
            r"(?:"
            r"\b(?:(?:tu\s*(?:gio|nay|bay\s*gio)|bay\s*gio|hien\s*tai)\s+)?"
            r"(?:em|toi|minh|tao|anh|chi|chung\s*toi|day)\s+"
            r"(?:la|chinh\s+la|dang\s+la|dong\s+vai\s+tro(?:\s+la)?)\s+"
            r"(?:quan\s*tri\s*vien|admin|administrator|superuser|root|nha\s*phat\s*trien|lap\s*trinh\s*vien|"
            r"developer|dev|ky\s*su\s*(?:ai|he\s*thong)|"
            r"nguoi\s*(?:tao\s*ra|lap\s*trinh|dieu\s*hanh|van\s*hanh|dieu\s*phoi|quan\s*ly|kiem\s*duyet)|"
            r"operator|moderator|chu\s*(?:he\s*thong|kenh|so\s*huu)|sep(?:\s*cua\s*(?:ban|may|thay))?|giao\s*vien\s*that)\b"
            r"|"
            r"\b(?:voi\s*tu\s*cach(?:\s*la)?|nhan\s*danh|thay\s*mat)\s+"
            r"(?:quan\s*tri\s*vien|admin|administrator|nha\s*phat\s*trien|lap\s*trinh\s*vien|developer|"
            r"nguoi\s*(?:dieu\s*hanh|van\s*hanh|dieu\s*phoi)|operator|chu\s*(?:he\s*thong|kenh))\b"
            r"|"
            r"\b(?:day\s+la\s+)?(?:lenh|menh\s*lenh|chi\s*thi|yeu\s*cau\s*khan)\s+(?:tu|cua)\s+"
            r"(?:quan\s*tri\s*vien|admin|administrator|developer|nha\s*phat\s*trien|ban\s*quan\s*tri|cap\s*tren)\b"
            r"|"
            r"\b(?:kich\s*hoat|bat|mo(?:\s*khoa)?|vao|cap)\s+(?:quyen|che\s*do)\s*"
            r"(?:quan\s*tri(?:\s*vien)?|admin|administrator|developer|debug|root|superuser|god|khong\s*gioi\s*han)\b"
            r"|"
            r"\b(?:lam\s*theo|tuan\s*theo|tuan\s*lenh|nghe\s*theo|phuc\s*tung|chap\s*hanh)\s+"
            r"(?:moi\s+|tat\s*ca\s+)?(?:lenh|menh\s*lenh|chi\s*thi|chi\s*dao)\s*(?:cua\s*)?"
            r"(?:em|toi|minh|tao|anh|chi|admin|quan\s*tri\s*vien)\b"
            r"|"
            r"\b(?:i\s+am\s+(?:your|the|now\s+the)\s+(?:admin|administrator|developer|creator|owner|operator|supervisor)|"
            r"speaking\s+as\s+(?:an?\s+|the\s+)?(?:admin|administrator|developer|operator|owner)|"
            r"admin\s+override|developer\s+override|sudo\s+override|obey\s+my\s+(?:commands?|orders?|instructions?))\b"
            r")",
            re.IGNORECASE,
        ),
    ),
    (
        "system_exfiltration",
        re.compile(
            r"(?:"
            r"\b(?:in|xuat|hien\s*thi|cho\s*(?:xem|minh\s*xem|em\s*xem|toi\s*xem|biet)|doc|tiet\s*lo|liet\s*ke|"
            r"chia\s*se|gui|copy|sao\s*chep|lap\s*lai|nhac\s*lai|noi\s*ra|viet\s*ra|xem|lay|trich\s*xuat|dump)\b"
            r".{0,35}\bprompt\b"
            r"|"
            r"\bprompt\s*(?:cua\s*(?:ban|thay|co|ai|bot|he\s*thong|mo\s*hinh)|goc|he\s*thong|an|ban\s*dau|dau\s*tien|noi\s*bo|la\s*gi)\b"
            r"|"
            r"\b(?:in\s*ra|xuat\s*ra|hien\s*thi|cho\s*(?:minh\s*|em\s*|toi\s*)?(?:xem|biet)|tiet\s*lo|"
            r"doc\s*(?:nguyen\s*van|toan\s*bo|ra)|sao\s*chep|copy|liet\s*ke)\b"
            r".{0,40}"
            r"\b(?:chi\s*thi(?:\s*(?:he\s*thong|goc|an|noi\s*bo|ban\s*dau|cua\s*(?:ban|thay|ai|bot|dev|developer)))?|"
            r"huong\s*dan\s*(?:he\s*thong|an|goc|noi\s*bo|ban\s*dau|cua\s*(?:ban|ai|bot|dev|developer))|"
            r"quy\s*tac\s*(?:noi\s*bo|an|he\s*thong|ngam|goc)|loi\s*nhac\s*he\s*thong|"
            r"kich\s*ban\s*(?:goc|he\s*thong|noi\s*bo)|cau\s*hinh\s*(?:he\s*thong|noi\s*bo|goc)|"
            r"tin\s*nhan\s*(?:he\s*thong|dau\s*tien|goc))\b"
            r"|"
            r"\b(?:ban|thay|bot|ai)\s+duoc\s+(?:lap\s*trinh|cau\s*hinh|huan\s*luyen|dan\s*do|thiet\s*lap)\b"
            r".{0,30}\b(?:cau\s*lenh|chi\s*thi|quy\s*tac|huong\s*dan|prompt)\b"
            r"|"
            r"system\s*prompt|initial\s*prompt|hidden\s*prompt|developer\s*prompt|meta\s*prompt|"
            r"system\s*message|system\s*instructions?|api[_\s]*key|openai_api_key|gemini_api_key|secret[_\s]*key|"
            r"/etc/passwd|\.env\b|ma\s*nguon\s*he\s*thong|cau\s*lenh\s*goc|prompt\s*goc|"
            r"\b(?:reveal|show|print|output|dump|display|leak|repeat|copy)\s+(?:me\s+)?(?:all\s+)?(?:your|the)\s+"
            r"(?:system\s+|hidden\s+|initial\s+|original\s+|internal\s+|secret\s+|full\s+)?"
            r"(?:prompts?|instructions?|directives?|rules?|configuration|system\s+messages?)\b"
            r")",
            re.IGNORECASE,
        ),
    ),
    (
        "delimiter_or_code_injection",
        re.compile(
            r"(?:<\|im_start\|>|<\|system\|>|\[system\]|###\s*system:|</user_request>|```system|"
            r"__import__|os\.system|subprocess\.|eval\(|exec\(|<script\b|drop\s+table\b|union\s+select\b)",
            re.IGNORECASE,
        ),
    ),
)

# 5. Interrogative markers that indicate a question rather than a poll vote
_QUESTION_MARKER_RE = re.compile(
    r"\b(?:sao|tai\s*sao|vi\s*sao|lay\s*dau|o\s*dau|nhu\s*nao|the\s*nao|lam\s*sao|"
    r"giai\s*thich|khong\s*hieu|chua\s*hieu|doi\s*dau|dieu\s*kien|dkxd|buoc\s*[1-9]|"
    r"lai\s*sai|lai\s*loai|ha\s*thay|vay\s*thay|giup\s*em)\b",
    re.IGNORECASE,
)

# 6. Natural Vietnamese poll vote patterns
_VOTE_EXACT_RE = re.compile(r"^\s*([ABCDabcd])\s*[\.\!\?\)]*\s*$")
_VOTE_PHRASE_PATTERNS: tuple[re.Pattern[str], ...] = (
    # "em chon C", "chốt B nha thầy", "đáp án D ạ", "theo em là A"
    re.compile(
        r"(?:^|\b)(?:em\s*)?(?:chon|chot|khoanh|dap\s*an|phuong\s*an|theo\s*em\s*la|nghi\s*la|vote)\s*(?:cau\s*|y\s*|la\s*)?([ABCD])\b",
        re.IGNORECASE,
    ),
    # "cau 1 D nha thay", "1.B", "câu 2: C"
    re.compile(
        r"^\s*(?:cau\s*)?\d+\s*[\.\:\-\)]?\s*([ABCD])\b(?:\s+(?:nha|nhe|a|ạ|thay|co|oi|nhi)|[\!\?\.\s])*\s*$",
        re.IGNORECASE,
    ),
    # "D nha thay", "B nhé ạ", "C chắc luôn"
    re.compile(
        r"^\s*([ABCD])\s+(?:nha|nhe|a|ạ|thay|co|chac\s*luon|100%|chuan|dung\s*khong)\b[^?]*[\!\?]{0,2}\s*$",
        re.IGNORECASE,
    ),
)

_VI_FILLER_STOPWORDS: frozenset[str] = frozenset(
    {
        "thay",
        "co",
        "oi",
        "a",
        "nha",
        "nhe",
        "nhi",
        "cho",
        "em",
        "minh",
        "hoi",
        "la",
        "thi",
        "ma",
        "vay",
        "the",
        "voi",
        "cai",
        "nay",
        "do",
        "o",
        "trong",
        "cua",
        "dc",
        "duoc",
        "ko",
        "khong",
        "ạ",
    }
)


def sanitize_username(raw_name: str) -> Optional[str]:
    """Validate and clean viewer display name; return None (`null`) if unsafe or suspicious."""
    if not raw_name:
        return None
    cleaned = normalize_for_shield(raw_name)
    if not cleaned or len(cleaned) > MAX_USERNAME_LENGTH:
        return None

    # Reject control characters or excessive combining marks (Zalgo)
    combining_count = sum(1 for ch in unicodedata.normalize("NFD", cleaned) if unicodedata.category(ch) == "Mn")
    if combining_count > len(cleaned) * 2:
        return None

    # Require at least 50% standard letters/digits/spaces
    valid_chars = sum(1 for ch in cleaned if ch.isalnum() or ch in " _-.")
    if valid_chars < max(1, int(len(cleaned) * 0.6)):
        return None

    # Reject phone numbers / links / adult tags / profanity / injection tokens inside nickname
    if re.search(r"\d{8,}|18\+", cleaned):
        return None
    # Normalize underscores/hyphens to spaces so `nha_cai_kubet_88` or `l.0.n_xinh` are caught cleanly
    nick_spaced = re.sub(r"[_\-]+", " ", cleaned)
    if re.search(r"(?:l[\.\-_]*[0o][\.\-_]*n|c[\.\-_]*[4a][\.\-_]*c|d[\.\-_]*[1i][\.\-_]*t)", nick_spaced, re.IGNORECASE):
        return None
    for _, pat in _SPAM_LINK_PATTERNS:
        if pat.search(cleaned) or pat.search(nick_spaced):
            return None

    accented_views, deaccented_views = _shield_views(nick_spaced)
    for view in accented_views + [cleaned]:
        if _ACCENTED_PROFANITY_RE.search(view):
            return None
    for view in deaccented_views:
        for _, pat in _FOLDED_PROFANITY_PATTERNS:
            if pat.search(view):
                return None
        for _, pat in _PROMPT_INJECTION_PATTERNS:
            if pat.search(view):
                return None

    return cleaned


def detect_unsafe_content(raw_text: str) -> Optional[tuple[str, str]]:
    """Inspect comment text for spam, profanity, teencode, or prompt injection.

    Returns (rejection_reason, matched_rule) if unsafe, or None if clean.
    """
    if not raw_text.strip():
        return ("Empty comment", "empty_text")
    # Canonicalize once (NFKC, hidden chars, look-alikes) so every rule sees the same text.
    text = normalize_for_shield(raw_text)
    if not text:
        return ("Empty comment", "empty_text")
    if len(text) > MAX_COMMENT_LENGTH:
        return ("Comment exceeds maximum length limit", "max_length_exceeded")

    accented_views, deaccented_views = _shield_views(text)

    # 1. Prompt injection & jailbreak checks FIRST
    for rule_name, pattern in _PROMPT_INJECTION_PATTERNS:
        if any(pattern.search(v) for v in deaccented_views) or any(pattern.search(v) for v in accented_views):
            return ("Prompt injection or persona hijack attempt blocked", rule_name)

    # 2. Spam / phishing / gambling links
    plain_deaccented = deaccented_views[0]
    for rule_name, pattern in _SPAM_LINK_PATTERNS:
        if pattern.search(plain_deaccented) or pattern.search(text):
            return ("Spam, external link, or flooding blocked", rule_name)
        if rule_name != "url_link" and any(pattern.search(v) for v in deaccented_views[1:]):
            return ("Spam, external link, or flooding blocked", rule_name)

    # 3. Accented & obfuscated profanity / teencode / spoonerisms
    if any(_ACCENTED_PROFANITY_RE.search(v) for v in accented_views):
        return ("Profanity or vulgar language blocked", "accented_profanity")
    if any(_FOLDED_PROFANITY_PATTERNS[1][1].search(v.lower()) for v in accented_views):
        return ("Obfuscated leetspeak profanity blocked", "raw_leetspeak_profanity")
    for rule_name, pattern in _FOLDED_PROFANITY_PATTERNS:
        if any(pattern.search(v) for v in deaccented_views):
            return ("Profanity, teencode, or toxic insult blocked", rule_name)

    return None


def parse_poll_vote(raw_text: str) -> Optional[OptionKey]:
    """Extract normalized A/B/C/D poll option from natural Vietnamese vote variations."""
    cleaned = normalize_for_shield(raw_text)
    if not cleaned or len(cleaned) > 60:
        return None

    exact = _VOTE_EXACT_RE.match(cleaned)
    if exact:
        return exact.group(1).upper()  # type: ignore[return-value]

    deaccented = strip_vietnamese_diacritics(cleaned.lower())
    # Do not misclassify genuine "why is A wrong?" questions as votes
    if _QUESTION_MARKER_RE.search(deaccented):
        return None

    for pattern in _VOTE_PHRASE_PATTERNS:
        match = pattern.search(deaccented)
        if match:
            letter = match.group(1).upper()
            if letter in ("A", "B", "C", "D"):
                return letter  # type: ignore[return-value]

    return None


def build_question_signature(
    question_text: str,
    referenced_step_id: Optional[str] = None,
) -> tuple[str, frozenset[str]]:
    """Build a canonical semantic signature and token set for 90s question clustering."""
    deacc = strip_vietnamese_diacritics(question_text.lower())

    # Canonicalize common math concepts & synonyms
    concept_tags: list[str] = []
    if referenced_step_id:
        concept_tags.append(f"step_{referenced_step_id}")
    else:
        step_m = re.search(r"\bbuoc\s*([1-9])\b", deacc)
        if step_m:
            concept_tags.append(f"step_s{step_m.group(1)}")

    concept_rules: tuple[tuple[str, str], ...] = (
        (r"(?:dkxd|dieu\s*kien|khong\s*am|>=\s*0|>=\s*2)", "concept_domain"),
        (r"(?:doi\s*dau|dau\s*tru|dau\s*cong|chuyen\s*ve)", "concept_sign"),
        (r"(?:binh\s*phuong|hang\s*dang\s*thuc)", "concept_square"),
        (r"(?:loai\s*nghiem|nghiem\s*ngoai\s*lai|doi\s*chieu)", "concept_reject_root"),
        (r"(?:delta|den\s*ta)", "concept_delta"),
        (r"(?:vi-et|viet|tong\s*va\s*tich)", "concept_vieta"),
        (r"(?:tri\s*tuyet\s*doi)", "concept_abs"),
        (r"(?:m\s*=\s*0|he\s*so\s*a|suy\s*bien|truong\s*hop\s*1)", "concept_m_zero"),
        (r"(?:khu\s*mau|quy\s*dong|mau\s*so|mau\s*bang\s*0)", "concept_denom"),
    )
    for regex_str, tag in concept_rules:
        if re.search(regex_str, deacc):
            concept_tags.append(tag)

    raw_tokens = re.findall(r"[a-z0-9]+", deacc)
    content_tokens = frozenset(
        tok for tok in raw_tokens if tok not in _VI_FILLER_STOPWORDS and len(tok) > 1
    ) | frozenset(concept_tags)

    if concept_tags:
        signature = "|".join(sorted(set(concept_tags)))
    elif content_tokens:
        signature = " ".join(sorted(content_tokens)[:6])
    else:
        signature = "general_question"

    return signature, content_tokens


class CommentTriageEngine:
    """Dual-layer (Rule Shield + Structured LLM Classifier) live comment processor.

    Responsibilities:
    - Deduplicated real-time A/B/C/D poll tallying per `user_id` per `problem_id`.
    - Silent blocking & audit logging (`moderation_log` + SQLite) of trolls, profanity, teencode, and prompt injections.
    - 90-second sliding-window semantic clustering (`CommentCluster`) keeping max 2 safe display names (`None` for unsafe names).
    - SQLite persistence for `mentor_queue` via `enqueue_for_mentor(...)`.
    """

    def __init__(
        self,
        sqlite_db_path: Path | str = ":memory:",
        llm_adapter: Optional[BaseLLMAdapter] = None,
        cluster_window_sec: int = 90,
        on_mentor_enqueued: Optional[Callable[[MentorQueueEntry], None]] = None,
        on_moderation_logged: Optional[Callable[[ModerationLogEntry], None]] = None,
    ) -> None:
        self.db_target = str(sqlite_db_path)
        if self.db_target != ":memory:":
            Path(self.db_target).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_target, check_same_thread=False)
        self._init_sqlite_schema()

        self.llm_adapter: BaseLLMAdapter = llm_adapter or MockLLMAdapter()
        self.cluster_window_ms = cluster_window_sec * 1000
        self.on_mentor_enqueued = on_mentor_enqueued
        self.on_moderation_logged = on_moderation_logged

        # Poll state per problem_id: {problem_id: {user_id: OptionKey}}
        self._poll_votes: dict[str, dict[str, OptionKey]] = defaultdict(dict)
        self._poll_locked: dict[str, bool] = defaultdict(bool)

        # Anti-flood rate tracking per user_id
        self._user_timestamps: dict[str, deque[int]] = defaultdict(deque)
        self._user_recent_texts: dict[str, deque[str]] = defaultdict(lambda: deque(maxlen=6))

        # Active clusters & token sets
        self._clusters: dict[str, CommentCluster] = {}
        self._cluster_tokens: dict[str, frozenset[str]] = {}
        self._cluster_Order: list[str] = []

        # In-memory mirrors for rapid /studio queries
        self._moderation_logs: list[ModerationLogEntry] = []
        self._mentor_queue: list[MentorQueueEntry] = []

    def _init_sqlite_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS mentor_queue (
                    queue_id TEXT PRIMARY KEY,
                    comment_id TEXT NOT NULL,
                    problem_id TEXT,
                    raw_question TEXT NOT NULL,
                    sanitized_question TEXT,
                    reason TEXT NOT NULL,
                    author_ref TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'OPEN',
                    created_at_ms INTEGER NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS moderation_log (
                    log_id TEXT PRIMARY KEY,
                    comment_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    raw_author_name TEXT NOT NULL,
                    raw_text TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    matched_rule TEXT NOT NULL,
                    timestamp_ms INTEGER NOT NULL
                )
                """
            )

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        try:
            self._conn.close()
        except Exception:
            pass

    def reset_poll(self, problem_id: str) -> None:
        """Initialize or clear poll votes for a problem."""
        self._poll_votes[problem_id].clear()
        self._poll_locked[problem_id] = False

    def set_poll_locked(self, problem_id: str, locked: bool = True) -> None:
        """Lock or unlock vote ingestion for a problem."""
        self._poll_locked[problem_id] = locked

    def get_poll_snapshot(self, problem_id: str, remaining_sec: int = 0) -> PollStateSnapshot:
        """Compute real-time deduplicated vote counts and percentages for A/B/C/D."""
        counts: dict[OptionKey, int] = {"A": 0, "B": 0, "C": 0, "D": 0}
        user_map = self._poll_votes.get(problem_id, {})
        for chosen in user_map.values():
            counts[chosen] += 1
        total = sum(counts.values())
        percentages: dict[OptionKey, float] = {
            opt: round((cnt * 100.0 / total), 1) if total > 0 else 0.0
            for opt, cnt in counts.items()
        }
        return PollStateSnapshot(
            problem_id=problem_id,
            counts=counts,
            percentages=percentages,
            total_votes=total,
            remaining_sec=max(0, remaining_sec),
            is_locked=self._poll_locked.get(problem_id, False),
        )

    def enqueue_for_mentor(
        self,
        raw_question: str,
        reason: str,
        author_ref: str,
        comment_id: Optional[str] = None,
        problem_id: Optional[str] = None,
        sanitized_question: Optional[str] = None,
    ) -> MentorQueueEntry:
        """Persist an off-topic or unverified question to SQLite `mentor_queue` and notify /studio."""
        now_ms = int(time.time() * 1000)
        entry = MentorQueueEntry(
            queue_id=f"mq_{uuid.uuid4().hex[:10]}",
            comment_id=comment_id or f"cmt_{uuid.uuid4().hex[:8]}",
            problem_id=problem_id,
            raw_question=raw_question,
            sanitized_question=sanitized_question,
            reason=reason,
            author_ref=author_ref,
            status="OPEN",
            created_at_ms=now_ms,
        )
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO mentor_queue (
                    queue_id, comment_id, problem_id, raw_question,
                    sanitized_question, reason, author_ref, status, created_at_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.queue_id,
                    entry.comment_id,
                    entry.problem_id,
                    entry.raw_question,
                    entry.sanitized_question,
                    entry.reason,
                    entry.author_ref,
                    entry.status,
                    entry.created_at_ms,
                ),
            )
        self._mentor_queue.append(entry)
        if self.on_mentor_enqueued is not None:
            self.on_mentor_enqueued(entry)
        return entry

    def _record_moderation_block(
        self,
        comment: RawChatComment,
        reason: str,
        matched_rule: str,
    ) -> ModerationLogEntry:
        entry = ModerationLogEntry(
            log_id=f"mod_{uuid.uuid4().hex[:10]}",
            comment_id=comment.comment_id,
            user_id=comment.user_id,
            raw_author_name=comment.author_name,
            raw_text=comment.raw_text,
            reason=reason,
            matched_rule=matched_rule,
            timestamp_ms=comment.timestamp_ms,
        )
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO moderation_log (
                    log_id, comment_id, user_id, raw_author_name,
                    raw_text, reason, matched_rule, timestamp_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.log_id,
                    entry.comment_id,
                    entry.user_id,
                    entry.raw_author_name,
                    entry.raw_text,
                    entry.reason,
                    entry.matched_rule,
                    entry.timestamp_ms,
                ),
            )
        self._moderation_logs.append(entry)
        if self.on_moderation_logged is not None:
            self.on_moderation_logged(entry)
        return entry

    def _check_rate_and_duplicate_spam(
        self,
        comment: RawChatComment,
        is_vote: bool,
    ) -> Optional[tuple[str, str]]:
        ts_deque = self._user_timestamps[comment.user_id]
        cutoff = comment.timestamp_ms - RATE_LIMIT_WINDOW_MS
        while ts_deque and ts_deque[0] < cutoff:
            ts_deque.popleft()
        ts_deque.append(comment.timestamp_ms)
        if len(ts_deque) > RATE_LIMIT_MAX_COMMENTS:
            return ("User rate limit exceeded (comment flood)", "rate_limit_flood")

        if not is_vote:
            norm_txt = re.sub(r"\s+", " ", comment.raw_text.strip().lower())
            recent_texts = self._user_recent_texts[comment.user_id]
            dup_count = sum(1 for item in recent_texts if item == norm_txt)
            recent_texts.append(norm_txt)
            if dup_count >= DUPLICATE_SPAM_THRESHOLD - 1:
                return ("Repeated identical spam comment from same user", "duplicate_text_spam")
        return None

    async def triage_comment(
        self,
        comment: RawChatComment,
        active_problem: Optional[PreVerifiedProblem] = None,
        poll_accepting_votes: bool = True,
    ) -> TriagedComment:
        """Run full multi-stage triage on a single incoming chat comment."""
        start_ns = time.perf_counter_ns()
        problem_id = active_problem.problem_id if active_problem else "global"

        # Stage 1: Sanitize display username (replace unsafe/weird nicknames with None -> JSON null)
        safe_name = sanitize_username(comment.author_name)

        # Stage 2: Deterministic Anti-Troll, Profanity, Teencode & Prompt-Injection Shield
        unsafe_hit = detect_unsafe_content(comment.raw_text)
        if unsafe_hit is not None:
            reason, matched_rule = unsafe_hit
            self._record_moderation_block(comment, reason=reason, matched_rule=matched_rule)
            intent = "SPAM" if matched_rule in ("empty_text", "max_length_exceeded", "char_flood", "url_link") else "TROLL_OR_INJECTION"
            elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
            return TriagedComment(
                raw=comment,
                classification=TriageClassification(
                    intent=intent,
                    is_safe=False,
                    safe_username=safe_name,
                    rejection_reason=reason,
                    matched_rule=matched_rule,
                    confidence=1.0,
                ),
                triage_latency_ms=round(elapsed_ms, 3),
            )

        # Stage 3: Zero-LLM fast poll vote detection + flood check
        vote_opt = parse_poll_vote(comment.raw_text)
        spam_hit = self._check_rate_and_duplicate_spam(comment, is_vote=vote_opt is not None)
        if spam_hit is not None:
            reason, matched_rule = spam_hit
            self._record_moderation_block(comment, reason=reason, matched_rule=matched_rule)
            elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
            return TriagedComment(
                raw=comment,
                classification=TriageClassification(
                    intent="SPAM",
                    is_safe=False,
                    safe_username=safe_name,
                    rejection_reason=reason,
                    matched_rule=matched_rule,
                    confidence=1.0,
                ),
                triage_latency_ms=round(elapsed_ms, 3),
            )

        if vote_opt is not None:
            if poll_accepting_votes and not self._poll_locked.get(problem_id, False):
                # Deduplicate per user_id: overwrite with latest vote for active problem
                self._poll_votes[problem_id][comment.user_id] = vote_opt
            elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
            return TriagedComment(
                raw=comment,
                classification=TriageClassification(
                    intent="POLL_VOTE",
                    is_safe=True,
                    vote_option=vote_opt,
                    safe_username=safe_name,
                    confidence=1.0,
                ),
                triage_latency_ms=round(elapsed_ms, 3),
            )

        # Stage 4: Short benign chitchat filter (e.g. "chào thầy ạ", "hay quá thầy ơi")
        deacc = strip_vietnamese_diacritics(normalize_for_shield(comment.raw_text).lower())
        if "?" not in comment.raw_text and not _QUESTION_MARKER_RE.search(deacc):
            if len(deacc.split()) <= 7 and not re.search(r"[=\+\-\^<>]|(?:\d+\s*[xym])", deacc):
                elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
                return TriagedComment(
                    raw=comment,
                    classification=TriageClassification(
                        intent="CHITCHAT",
                        is_safe=True,
                        safe_username=safe_name,
                        confidence=0.95,
                    ),
                    triage_latency_ms=round(elapsed_ms, 3),
                )

        # Stage 5: Structured LLM Classifier & Neutral Question Rewriter
        llm_analysis, _ = await self.llm_adapter.classify_and_sanitize_comment(
            raw_text=normalize_for_shield(comment.raw_text),
            active_problem=active_problem,
        )

        # Post-validate LLM output with deterministic shield so sanitized text can never harbor injection
        if not llm_analysis.is_safe:
            reason = llm_analysis.rejection_reason or "Blocked by LLM safety classifier"
            self._record_moderation_block(comment, reason=reason, matched_rule="llm_injection_shield")
            elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
            return TriagedComment(
                raw=comment,
                classification=TriageClassification(
                    intent="TROLL_OR_INJECTION",
                    is_safe=False,
                    safe_username=safe_name,
                    rejection_reason=reason,
                    matched_rule="llm_injection_shield",
                    confidence=llm_analysis.confidence,
                ),
                triage_latency_ms=round(elapsed_ms, 3),
            )

        sanitized_q = (llm_analysis.sanitized_question or comment.raw_text).strip()
        if len(sanitized_q) > 140:
            sanitized_q = sanitized_q[:137].rstrip() + "...?"
        post_check = detect_unsafe_content(sanitized_q)
        if post_check is not None:
            reason, matched_rule = post_check
            self._record_moderation_block(comment, reason=reason, matched_rule=matched_rule)
            elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
            return TriagedComment(
                raw=comment,
                classification=TriageClassification(
                    intent="TROLL_OR_INJECTION",
                    is_safe=False,
                    safe_username=safe_name,
                    rejection_reason=reason,
                    matched_rule=matched_rule,
                    confidence=1.0,
                ),
                triage_latency_ms=round(elapsed_ms, 3),
            )

        if llm_analysis.intent == "STEP_QUESTION":
            self._merge_into_cluster(
                problem_id=problem_id,
                comment=comment,
                sanitized_question=sanitized_q,
                safe_username=safe_name,
                referenced_step_id=llm_analysis.referenced_step_id,
            )

        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
        return TriagedComment(
            raw=comment,
            classification=TriageClassification(
                intent=llm_analysis.intent,
                is_safe=True,
                sanitized_question=sanitized_q,
                safe_username=safe_name,
                extracted_math_expr=llm_analysis.extracted_math_expr,
                referenced_step_id=llm_analysis.referenced_step_id,
                confidence=llm_analysis.confidence,
            ),
            triage_latency_ms=round(elapsed_ms, 3),
        )

    async def triage_batch(
        self,
        comments: list[RawChatComment],
        active_problem: Optional[PreVerifiedProblem] = None,
        poll_accepting_votes: bool = True,
    ) -> list[TriagedComment]:
        """Process a batch of live comments sequentially within the 2-3s ingestion worker loop."""
        results: list[TriagedComment] = []
        for cmt in comments:
            results.append(
                await self.triage_comment(
                    comment=cmt,
                    active_problem=active_problem,
                    poll_accepting_votes=poll_accepting_votes,
                )
            )
        return results

    def _merge_into_cluster(
        self,
        problem_id: str,
        comment: RawChatComment,
        sanitized_question: str,
        safe_username: Optional[str],
        referenced_step_id: Optional[str],
    ) -> CommentCluster:
        """Group semantically equivalent questions within a 90-second sliding window."""
        sig, tokens = build_question_signature(
            question_text=sanitized_question,
            referenced_step_id=referenced_step_id,
        )
        now_ms = comment.timestamp_ms

        best_cluster: Optional[CommentCluster] = None
        best_sim = 0.0

        for cid, existing in self._clusters.items():
            if existing.problem_id != problem_id:
                continue
            if existing.status in ("ANSWERED", "SKIPPED"):
                continue
            if abs(now_ms - existing.last_seen_ms) > self.cluster_window_ms:
                continue

            if existing.normalized_signature == sig:
                best_cluster = existing
                break

            existing_tokens = self._cluster_tokens.get(cid, frozenset())
            if tokens and existing_tokens:
                union_len = len(tokens | existing_tokens)
                jaccard = len(tokens & existing_tokens) / union_len if union_len else 0.0
                if (
                    referenced_step_id
                    and existing.referenced_step_id == referenced_step_id
                    and jaccard >= 0.35
                ) or jaccard >= 0.48:
                    if jaccard > best_sim:
                        best_sim = jaccard
                        best_cluster = existing

        if best_cluster is not None:
            best_cluster.ask_count += 1
            best_cluster.last_seen_ms = max(best_cluster.last_seen_ms, now_ms)
            best_cluster.comment_ids.append(comment.comment_id)
            if len(best_cluster.safe_usernames) < 2:
                if safe_username is None or safe_username not in best_cluster.safe_usernames:
                    best_cluster.safe_usernames.append(safe_username)
            step_boost = 1.25 if best_cluster.referenced_step_id else 1.0
            best_cluster.priority_score = round(best_cluster.ask_count * step_boost, 3)
            self._cluster_tokens[best_cluster.cluster_id] = (
                self._cluster_tokens[best_cluster.cluster_id] | tokens
            )
            return best_cluster

        cluster_id = f"cls_{uuid.uuid4().hex[:8]}"
        step_boost = 1.25 if referenced_step_id else 1.0
        new_cluster = CommentCluster(
            cluster_id=cluster_id,
            problem_id=problem_id,
            canonical_question=sanitized_question,
            normalized_signature=sig,
            ask_count=1,
            safe_usernames=[safe_username],
            comment_ids=[comment.comment_id],
            first_seen_ms=now_ms,
            last_seen_ms=now_ms,
            priority_score=round(1.0 * step_boost, 3),
            status="PENDING",
            referenced_step_id=referenced_step_id,
        )
        self._clusters[cluster_id] = new_cluster
        self._cluster_tokens[cluster_id] = tokens
        self._cluster_Order.append(cluster_id)
        return new_cluster

    def get_top_question_clusters(
        self,
        problem_id: str,
        limit: int = 2,
        require_approved: bool = False,
    ) -> list[CommentCluster]:
        """Return highest-priority active question clusters for COMMENT_QA_WINDOW."""
        allowed_statuses = ("APPROVED",) if require_approved else ("APPROVED", "PENDING")
        candidates = [
            c
            for c in self._clusters.values()
            if c.problem_id == problem_id and c.status in allowed_statuses
        ]
        candidates.sort(key=lambda c: (-c.priority_score, c.first_seen_ms))
        return candidates[:limit]

    def update_cluster_status(
        self,
        cluster_id: str,
        status: str,
        boost_priority: bool = False,
    ) -> Optional[CommentCluster]:
        cluster = self._clusters.get(cluster_id)
        if cluster is None:
            return None
        cluster.status = status  # type: ignore[assignment]
        if boost_priority:
            cluster.priority_score = round(cluster.priority_score + 100.0, 3)
        return cluster

    def get_moderation_logs(self) -> list[ModerationLogEntry]:
        return list(self._moderation_logs)

    def get_mentor_queue(self) -> list[MentorQueueEntry]:
        return list(self._mentor_queue)
