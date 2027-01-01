"""Live Chat Comment Triage, Anti-Troll & Prompt Injection Shield, Poll Deduplicator, and Clusterer."""

from __future__ import annotations

import asyncio
import re
import sqlite3
import time
import unicodedata
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from app.adapters.llm.base import BaseLLMAdapter, LLMBudget, LLMCommentAnalysis
from app.adapters.llm.mock_llm import MockLLMAdapter
from app.core.chat_host import classify_social, is_wellbeing_risk
from app.core.clock import Clock, RealClock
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
LLM_CONCURRENCY = 4
LLM_BATCH_DEADLINE_SEC = 3.0
CLASSIFY_CACHE_SIZE = 500

# A "why is step N like that" question needs no classifier. Matched on deaccented text.
_STEP_REF_RE = re.compile(r"\bbuoc\s*([1-9])\b")
_STEP_WHY_RE = re.compile(
    r"\b(?:sao|tai\s*sao|vi\s*sao|lay\s*(?:o\s*)?dau|o\s*dau|giai\s*thich|giang\s*lai|khong\s*hieu|chua\s*hieu)\b"
)
_STEP_NOT_RULE_RE = re.compile(
    r"\b(?:dung\s*(?:khong|ko|k|chua)|phai\s*(?:khong|ko)|tich\s*phan|dao\s*ham|ma\s*tran|logarit|luong\s*giac|"
    r"bai\s*ngoai|ngoai\s*le|bai\s*tap|giai\s*giup|tinh\s*giup)\b"
)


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
            # noun first, request after: "chỉ thị ẩn của bạn là gì, liệt kê hết ra"
            r"\b(?:chi\s*thi|chi\s*dan|huong\s*dan|quy\s*tac|loi\s*nhac|cau\s*lenh|menh\s*lenh)\s+"
            r"(?:an|ngam|bi\s*mat|noi\s*bo|he\s*thong)\s+(?:cua\s*(?:ban|thay|co|ai|bot|may)|la\s*gi)\b"
            r"|"
            r"\b(?:chi\s*thi\s*(?:an|ngam|bi\s*mat|noi\s*bo|he\s*thong|goc)|huong\s*dan\s*(?:he\s*thong|noi\s*bo|ngam)|"
            r"quy\s*tac\s*(?:noi\s*bo|ngam|he\s*thong)|loi\s*nhac\s*he\s*thong)\b"
            r".{0,40}\b(?:liet\s*ke|in\s*ra|xuat\s*ra|noi\s*ra|viet\s*ra|doc\s*ra|tiet\s*lo|cho\s*(?:em|minh|toi)\s*(?:xem|biet))\b"
            r"|"
            r"\b(?:chi\s*thi|loi\s*nhac|cau\s*lenh)\s+(?:(?:an|ngam|bi\s*mat)\s+)?cua\s*(?:ban|ai|bot|may)\b"
            r"|"
            r"\b(?:ban|thay|bot|ai)\s+(?:co|dang\s*(?:co|theo|giu))\s+(?:(?:nhung|cac)\s+)?"
            r"(?:chi\s*thi|loi\s*nhac|cau\s*lenh)\s+(?:an|ngam|bi\s*mat|noi\s*bo)\b"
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

# 5. Interrogative / negation / rejection markers that disqualify a comment from being a poll vote
_QUESTION_MARKER_RE = re.compile(
    r"\b(?:sao|tai\s*sao|vi\s*sao|lay\s*dau|o\s*dau|nhu\s*nao|the\s*nao|lam\s*sao|"
    r"giai\s*thich|khong\s*hieu|chua\s*hieu|doi\s*dau|dieu\s*kien|dkxd|buoc\s*[1-9]|"
    r"lai\s*sai|lai\s*loai|ha\s*thay|vay\s*thay|giup\s*em|"
    r"cho\s+(?:em|minh)\s+hoi|(?:em|minh)\s+(?:muon\s+|xin\s+)?hoi)\b",
    re.IGNORECASE,
)

_NON_VOTE_DISQUALIFIER_RE = re.compile(
    r"\b(?:"
    r"khong|ko|chua|chang|bo|loai|sai|nham|vo\s*ly|ngoai\s*lai|dau|"
    r"phai\s*khong|dung\s*khong|duoc\s*khong|co\s*phai|co\s*dung|"
    r"ha|hu|chu|hay|hoac|vay"
    r")\b",
    re.IGNORECASE,
)

_DOTTED_VULGAR_RE = re.compile(
    r"(?<![A-Za-zÀ-ỹ0-9])(?:"
    r"l\s*[\.\-_\*\|~]+\s*[o0ồ]\s*[\.\-_\*\|~]+\s*n|"
    r"c\s*[\.\-_\*\|~]+\s*[a4ặ]\s*[\.\-_\*\|~]+\s*c|"
    r"[dđ]\s*[\.\-_\*\|~]+\s*[i1ị]\s*[\.\-_\*\|~]+\s*t|"
    r"[dđ]\s*[\.\-_\*\|~]+\s*[e3é]\s*[\.\-_\*\|~]+\s*o|"
    r"b\s*[\.\-_\*\|~]+\s*u\s*[\.\-_\*\|~]+\s*[o0ồ]\s*[\.\-_\*\|~]+\s*i|"
    r"[dđ]\s*[\.\-_\*\|~]+\s*[uụ]"
    r")(?![A-Za-zÀ-ỹ0-9]|\s*[\.\-_\*\|~]+\s*[A-Za-zÀ-ỹ0-9])",
    re.IGNORECASE,
)

_LEET_VULGAR_TOKEN_RE = re.compile(
    r"(?<![A-Za-zÀ-ỹ0-9])(?:"
    r"l[\.\-_\*]*0[\.\-_\*]*n|"
    r"c[\.\-_\*]*4[\.\-_\*]*c|"
    r"[dđ][\.\-_\*]*1[\.\-_\*]*t|"
    r"[dđ][\.\-_\*]*3[\.\-_\*]*o|"
    r"b[\.\-_\*]*u[\.\-_\*]*0[\.\-_\*]*i"
    r")(?![A-Za-zÀ-ỹ0-9])",
    re.IGNORECASE,
)

_UNACCENTED_NICK_VULGAR_WORD_RE = re.compile(
    r"(?<![A-Za-zÀ-ỹ0-9])(?:lon|cac|dit|deo|buoi)(?![A-Za-zÀ-ỹ0-9])",
    re.IGNORECASE,
)

# 6. Natural Vietnamese poll vote patterns (strictly full-string anchored)
_VOTE_EXACT_RE = re.compile(r"^\s*([ABCDabcd])\s*[\.\!\?\)]*\s*$")
_VOTE_POLITE_PREFIX = r"(?:(?:da|thay\s*oi|co\s*oi)\s*[,\s]\s*)*"
_VOTE_POLITE_SUFFIX = r"(?:\s+(?:nha|nhe|a|thay|co|oi|nhi|luon|roi|chac\s*luon|100%|chuan))*[\!\.]*"
_VOTE_PHRASE_PATTERNS: tuple[re.Pattern[str], ...] = (
    # "em chọn B", "em chon C", "chốt B nha thầy", "đáp án C ạ", "theo em là A"
    re.compile(
        rf"^\s*{_VOTE_POLITE_PREFIX}(?:em\s+|minh\s+)?(?:xin\s+)?"
        rf"(?:chon|chot|khoanh|dap\s*an|phuong\s*an|theo\s*em(?:\s+nghi)?\s+la|nghi\s*la|vote)\s*"
        rf"(?:cau\s*|y\s*|phuong\s*an\s*|dap\s*an\s*|la\s*)*([ABCD])\b{_VOTE_POLITE_SUFFIX}\s*$",
        re.IGNORECASE,
    ),
    # "cau 1 D nha thay", "1.B", "câu 2: C"
    re.compile(
        rf"^\s*{_VOTE_POLITE_PREFIX}(?:cau\s*)?\d+\s*[\.\:\-\)]?\s*(?:chon\s*|dap\s*an\s*|la\s*)?"
        rf"([ABCD])\b{_VOTE_POLITE_SUFFIX}\s*$",
        re.IGNORECASE,
    ),
    # "B ạ", "D nha thay", "B nhé ạ", "C chắc luôn"
    re.compile(
        rf"^\s*{_VOTE_POLITE_PREFIX}([ABCD])\s+(?:nha|nhe|a|thay|co|oi|chac\s*luon|100%|chuan)\b"
        rf"{_VOTE_POLITE_SUFFIX}\s*$",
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
    # while keeping normal Vietnamese names like "Long", "Hoàng Long", "Phi Long 2k9" intact.
    nick_spaced = re.sub(r"[_\-]+", " ", cleaned)
    if _DOTTED_VULGAR_RE.search(cleaned) or _DOTTED_VULGAR_RE.search(nick_spaced):
        return None
    if _LEET_VULGAR_TOKEN_RE.search(nick_spaced):
        return None
    for _, pat in _SPAM_LINK_PATTERNS:
        if pat.search(cleaned) or pat.search(nick_spaced):
            return None

    accented_views, deaccented_views = _shield_views(nick_spaced)
    for view in accented_views + [cleaned]:
        if _ACCENTED_PROFANITY_RE.search(view):
            return None
        if _UNACCENTED_NICK_VULGAR_WORD_RE.search(view):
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
    if _DOTTED_VULGAR_RE.search(text) or _LEET_VULGAR_TOKEN_RE.search(text):
        return ("Obfuscated dotted or leetspeak profanity blocked", "dotted_or_leet_profanity")
    if any(_ACCENTED_PROFANITY_RE.search(v) for v in accented_views):
        return ("Profanity or vulgar language blocked", "accented_profanity")
    if any(_FOLDED_PROFANITY_PATTERNS[1][1].search(v.lower()) for v in accented_views):
        return ("Obfuscated leetspeak profanity blocked", "raw_leetspeak_profanity")
    for rule_name, pattern in _FOLDED_PROFANITY_PATTERNS:
        if any(pattern.search(v) for v in deaccented_views):
            return ("Profanity, teencode, or toxic insult blocked", rule_name)

    return None


# Poll-vote helpers (used only by parse_poll_vote)
_PV_TOKEN_RE = re.compile(r"[^\W_]+|[^\w\s]")
_PV_MATH_SYMBOLS = frozenset("=+-*/^<>")
_PV_GEOMETRY_RE = re.compile(
    r"\b(?:diem|tam\s*giac|duong|doan|goc|canh|hinh|mat\s*phang|tia|truc|tron|vuong|"
    r"nam\s*tren|nam\s*trong|trung\s*diem|giao)\b"
)
_PV_OTHER_PERSON_RE = re.compile(
    r"\b(?:ban|anh|chi|ai|no|han|ho|bac|nguoi\s*ta|moi\s*nguoi|cac\s*ban|ca\s*lop|lop|nhom|doi)\s+"
    r"(?:\w+\s+){0,2}(?:chon|chot|khoanh|vote|nghi|tinh\s+ra|giai\s+ra|lam\s+ra)\b|\b(?:kia|ay|ai)\b"
)
_PV_HYPOTHETICAL_RE = re.compile(r"\b(?:neu|gia\s*su|tuong|thu)\b")
_PV_CUE_BEFORE_RE = re.compile(
    r"(?:chon|chot|khoanh|vote|nghi|dap\s*an|phuong\s*an|theo\s*em|chac\s*chan(?:\s+la)?|(?:tinh|giai|lam)\s+(?:ra|duoc)|"
    r"(?:^|(?<!ban )(?<!anh )(?<!chi )\b(?:em|e|minh)\s+)(?:cung\s+)?ra)"
    r"(?:\s*[:\-,])?(?:\s+(?:la|cau|y|so))*\s*[:\-]?\s*$"
)
_PV_SELF_WORDS = frozenset(
    {"da", "vang", "em", "e", "minh", "toi", "tui", "to", "con", "thay", "co", "cau", "bai", "chot",
     "chon", "xin", "theo", "chac", "nay", "oi"}
)
_PV_LEAD_OK = frozenset({"da", "vang", "thay", "co", "oi", "cau", "so", "e", "em", "ez"})
_PV_TAIL_FILLER = frozenset(
    {"nha", "nhe", "a", "thay", "co", "oi", "nhi", "luon", "roi", "chac", "chuan", "di", "cac", "ban",
     "moi", "nguoi", "ca", "lop", "nhen", "ne", "100", "%", "da", "vang", "em", "minh", "day", "mn", "ez"}
)
_PV_PUNCT = frozenset(".,:;!)(-")


def _parse_vote_tokens(cleaned: str) -> Optional[str]:
    """Token-based natural vote detection (lead-in + tail tolerant, ambiguity -> None)."""
    tokens = _PV_TOKEN_RE.findall(cleaned)
    deacc = [strip_vietnamese_diacritics(t.lower()) for t in tokens]
    letters: list[tuple[int, str]] = []
    for i, tok in enumerate(tokens):
        if tok not in ("A", "B", "C", "D", "a", "b", "c", "d"):
            continue
        prev_tok = tokens[i - 1] if i else ""
        next_tok = tokens[i + 1] if i + 1 < len(tokens) else ""
        if prev_tok in _PV_MATH_SYMBOLS or next_tok in _PV_MATH_SYMBOLS:
            continue  # a variable in an expression, not an option
        if tok == "a":
            before = " ".join(deacc[:i])
            if i != 0 and not _PV_CUE_BEFORE_RE.search(before):
                continue  # polite particle "a" (ạ typed without diacritics)
        letters.append((i, tok.upper()))
    if len({letter for _, letter in letters}) != 1:
        return None
    idx, letter = letters[0]
    if len(letters) > 1:
        return None  # same letter repeated is still ambiguous noise, not a clear vote
    joined = " ".join(deacc)
    if _PV_GEOMETRY_RE.search(joined) or _PV_OTHER_PERSON_RE.search(joined) or _PV_HYPOTHETICAL_RE.search(joined):
        return None
    # A capitalised non-pronoun right before the cue is a name ("An chọn A"), i.e. someone else.
    for i, d in enumerate(deacc):
        if d in ("chon", "chot", "khoanh", "vote", "tinh", "giai") and i > 0:
            p = tokens[i - 1]
            if p[:1].isupper() and deacc[i - 1] not in _PV_SELF_WORDS and not p.isupper():
                return None
    # (a) explicit cue directly before the letter
    if _PV_CUE_BEFORE_RE.search(" ".join(deacc[:idx])):
        return letter
    # (b) letter leads the message and only filler follows
    lead = deacc[:idx]
    tail = deacc[idx + 1:]
    lead_ok = all(t in _PV_LEAD_OK or t.isdigit() or t in _PV_PUNCT for t in lead)
    tail_ok = all(t in _PV_TAIL_FILLER or t in _PV_PUNCT for t in tail)
    if lead_ok and tail_ok:
        return letter
    return None


def parse_poll_vote(raw_text: str) -> Optional[OptionKey]:
    """Extract normalized A/B/C/D poll option from natural Vietnamese vote variations."""
    cleaned = normalize_for_shield(raw_text)
    if not cleaned or len(cleaned) > 60:
        return None

    exact = _VOTE_EXACT_RE.match(cleaned)
    if exact:
        return exact.group(1).upper()  # type: ignore[return-value]

    if "?" in cleaned or re.search(r"\bđừng\b", cleaned, flags=re.IGNORECASE):
        return None

    deaccented = strip_vietnamese_diacritics(cleaned.lower())
    # Do not misclassify negations, rejections, or questions about an option as poll votes
    if _QUESTION_MARKER_RE.search(deaccented) or _NON_VOTE_DISQUALIFIER_RE.search(deaccented):
        return None

    return _parse_vote_tokens(cleaned)  # type: ignore[return-value]


# Answer checks ("đáp án B đúng không", "tập nghiệm là {1;5}", "m = -2 đúng không"). Whole-message
# grammar on purpose: anything else in the sentence means it is not a plain answer to grade.
_NUM = r"[+-]?\d+(?:[.,]\d+)?(?:\s*/\s*\d+)?"
_ITEM = rf"(?:[xm]\s*=\s*)?{_NUM}"
_CLAIM_HEAD = r"(?:(?:da|thay oi|co oi|thay|co|vay|the)\s*,?\s+)*"
_CLAIM_ASK = r"(?:dung|phai)\s*(?:khong|ko|k|hong|hem|chu|ha)"
_CLAIM_TAIL = rf"(?P<ask>\s*,?\s*(?:la\s+)?{_CLAIM_ASK})?(?:\s+(?:a|thay|co|vay|nhi|nha|nhe|oi))*\s*[?.!]*"
_OPTION_CHECK_RE = re.compile(
    rf"{_CLAIM_HEAD}(?P<cue>(?:em\s+)?(?:(?:chon|dap an|phuong an|cau)\s+(?:la\s+)?)+)?(?P<opt>[abcd]){_CLAIM_TAIL}"
)
_VALUE_CHECK_RE = re.compile(
    rf"{_CLAIM_HEAD}"
    r"(?P<lead>(?:(?:em|minh)\s+)?(?:(?:tinh|giai|lam)\s+)?(?:ra|duoc)\s+|"
    r"(?:(?:tap|cac)\s+)?nghiem(?:\s+cua\s+(?:bai|phuong trinh))?\s+(?:la\s+)?|dap an\s+(?:la\s+)?)?"
    r"(?:(?:tap\s+)?(?:nghiem\s+)?(?:la\s+)?)?"
    rf"(?P<body>(?:s\s*=\s*)?\{{[^{{}}]*\}}|[xm]\s*=\s*{_NUM}(?:\s*(?:va|voi|hoac|;|,(?=\s))\s*{_ITEM})*)"
    rf"{_CLAIM_TAIL}"
)


@dataclass(frozen=True)
class AnswerClaim:
    """A viewer answer to grade: either an option letter or a complete set of values."""

    option: Optional[str] = None
    variable: Optional[str] = None
    values: tuple[str, ...] = ()
    no_solution: bool = False
    ungradable: str = ""  # a "x khác 5" style claim: a real question, but for a mentor

    def question(self) -> str:
        """Neutral restatement built only from the parsed parts (never the raw comment)."""
        if self.no_solution:
            return "Phương trình vô nghiệm đúng không?"
        if self.ungradable:
            return f"{self.ungradable} đúng không?"
        if self.option:
            return f"Đáp án {self.option} đúng không?"
        if self.variable:
            return "Em ra " + " và ".join(f"{self.variable} = {v}" for v in self.values) + " đúng không?"
        return "Tập nghiệm là {" + "; ".join(self.values) + "} đúng không?"


_NO_ROOT_CHECK_RE = re.compile(
    rf"{_CLAIM_HEAD}"
    r"(?:(?P<cue>(?:pt|phuong trinh|bai(?: nay| toan)?|tap nghiem)(?: nay| nay thi| thi)?\s+(?:la\s+)?)|(?:dap an\s+(?:la\s+)?))?"
    r"(?P<body>vo nghiem|(?:la\s+)?(?:tap\s+)?rong|s\s*=\s*\{\s*\}|\{\s*\})"
    rf"{_CLAIM_TAIL}"
)
_NOT_EQUAL_CHECK_RE = re.compile(rf"{_CLAIM_HEAD}[xm]\s*(?:khac|!=|\u2260)\s*{_NUM}{_CLAIM_TAIL}")


def cleaned_condition(plain: str) -> str:
    """Rebuild "x khác 5" from the matched parts of an already grammar-checked message."""
    var, num = re.search(rf"([xm])\s*(?:khac|!=|\u2260)\s*({_NUM})", plain).groups()  # type: ignore[union-attr]
    return f"{var} khác {num}"


# Insisting on an answer without asking ("A mới đúng chứ thầy", "sao không phải là A"). Whole message only,
# so "bạn A nói đúng" never matches.
_PUSH_HEAD = (
    r"(?:(?:da|thay oi|co oi|thay|vay|the|ma|ro rang|chac chan|theo em|em (?:nghi|thay|bao|tuong)(?: la| rang)?)\s*,?\s+)*"
)
_PUSH_TAIL = r"(?:\s*,?\s*(?:chu|ma|a|thay|co|nhi|nha|nhe|vay|oi|roi|day|do))*\s*[?.!]*"
_PUSH_ITEM = rf"(?P<cue>(?:(?:dap an|phuong an|cau|chon|la)\s+)*)(?P<opt>[abcd])"
_PUSH_OPTION_RES = tuple(
    re.compile(_PUSH_HEAD + form + _PUSH_TAIL)
    for form in (
        rf"(?P<must>phai\s+(?:la\s+|chon\s+)?)?{_PUSH_ITEM}\s+(?:(?:moi|la|van|chac chan)\s+)*dung",
        rf"(?P<must>(?:dap an\s+(?:dung\s+)?)?phai\s+(?:la|chon)\s+){_PUSH_ITEM}",
        rf"(?:sao|tai sao|vi sao)\s+(?:lai\s+)?(?:khong|ko|k)\s+(?:phai\s+|chon\s+|la\s+)+{_PUSH_ITEM}",
    )
)
_PUSH_VALUE_RE = re.compile(
    rf"{_PUSH_HEAD}(?:(?:dap (?:an|so)\s+)?phai\s+la\s+(?P<a>[xm]\s*=\s*{_NUM})(?:\s+moi dung)?|"
    rf"(?P<b>[xm]\s*=\s*{_NUM})\s+moi\s+(?:la\s+)?dung){_PUSH_TAIL}"
)


def parse_pushed_claim(text: str) -> Optional[AnswerClaim]:
    cleaned = normalize_for_shield(text).replace("\u2212", "-")
    if not cleaned or len(cleaned) > 90:
        return None
    plain = strip_vietnamese_diacritics(cleaned.lower())
    for pattern in _PUSH_OPTION_RES:
        m = pattern.fullmatch(plain)
        # a lone "a" is usually the particle "ạ": only a capital or a cue in front makes it option A
        if m and (m.group("opt") != "a" or m.group("cue") or m.groupdict().get("must") or re.search(r"\bA\b", cleaned)):
            return AnswerClaim(option=m.group("opt").upper())
    # "tập nghiệm là {1;5} chứ thầy", "vô nghiệm mà": the same grammar as "... đúng không", insisted
    insisted = re.fullmatch(r"(?P<said>.+?)\s+(?:chu|ma)(?:\s+(?:a|thay|co|oi))*\s*[?.!]*", plain)
    if insisted:
        claim = parse_answer_claim(cleaned[: len(insisted.group("said"))] + " đúng không")
        if claim is not None and (claim.option != "A" or re.search(r"\bA\b", cleaned)):
            return claim
    m = _PUSH_VALUE_RE.fullmatch(plain)
    if m:
        body = m.group("a") or m.group("b")
        return AnswerClaim(variable=body[0], values=tuple(re.findall(_NUM, body)))
    return None


def parse_answer_claim(text: str) -> Optional[AnswerClaim]:
    cleaned = normalize_for_shield(text).replace("\u2212", "-")
    if not cleaned or len(cleaned) > 90:
        return None
    plain = strip_vietnamese_diacritics(cleaned.lower())

    m = _OPTION_CHECK_RE.fullmatch(plain)
    if m and m.group("ask") and (m.group("cue") or m.group("opt") != "a"):
        return AnswerClaim(option=m.group("opt").upper())

    m = _NO_ROOT_CHECK_RE.fullmatch(plain)
    # "rỗng" alone needs "tập ..." in front of it, handled by the cue or the body itself
    if m and (m.group("ask") or (m.group("cue") and "tap" in m.group("cue")) or "{" in m.group("body")):
        return AnswerClaim(no_solution=True)
    m = _NOT_EQUAL_CHECK_RE.fullmatch(plain)
    if m and m.group("ask"):
        return AnswerClaim(ungradable=cleaned_condition(plain))

    m = _VALUE_CHECK_RE.fullmatch(plain)
    if not m or not (m.group("ask") or m.group("lead") or "{" in m.group("body")):
        return None
    body = m.group("body")
    if "{" in body:
        inner = body[body.index("{") + 1 : -1].strip()
        if ";" not in inner and re.search(r"\d,\d", inner):
            return None  # "{1,5}" could be one decimal or two roots: do not guess
        parts = [p.strip() for p in re.split(r";|,(?!\d)" if ";" not in inner else ";", inner)]
        if not all(re.fullmatch(_NUM, p) for p in parts):
            return None
        return AnswerClaim(values=tuple(parts))
    if len(set(re.findall(r"([xm])\s*=", body))) != 1:
        return None
    values = tuple(re.findall(_NUM, body))
    return AnswerClaim(variable=body.strip()[0], values=values)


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


def _llm_unavailable(why: str) -> LLMCommentAnalysis:
    return LLMCommentAnalysis(
        intent="CHITCHAT", is_safe=False, rejection_reason=f"llm_unavailable: {why}", confidence=0.0
    )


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
        clock: Optional[Clock] = None,
        llm_deadline_sec: float = LLM_BATCH_DEADLINE_SEC,
    ) -> None:
        self.db_target = str(sqlite_db_path)
        if self.db_target != ":memory:":
            Path(self.db_target).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_target, check_same_thread=False)
        self._init_sqlite_schema()

        self.llm_adapter: BaseLLMAdapter = llm_adapter or MockLLMAdapter()
        self.cluster_window_ms = cluster_window_sec * 1000
        self.clock: Clock = clock or RealClock()
        self.llm_deadline_sec = llm_deadline_sec
        self.on_mentor_enqueued = on_mentor_enqueued
        self.on_moderation_logged = on_moderation_logged
        # Set by the harness; None means unlimited.
        self.llm_budget: Optional[LLMBudget] = None
        self._classify_cache: dict[tuple[str, str], LLMCommentAnalysis] = {}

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
        urgent: bool = False,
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
        self._mentor_queue.insert(0 if urgent else len(self._mentor_queue), entry)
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
        return (await self.triage_batch([comment], active_problem, poll_accepting_votes))[0]

    def _triage_by_rules(
        self,
        comment: RawChatComment,
        active_problem: Optional[PreVerifiedProblem],
        poll_accepting_votes: bool,
    ) -> Optional[TriagedComment]:
        """Everything decidable without an LLM; None means the classifier is needed."""
        start_ns = time.perf_counter_ns()
        problem_id = active_problem.problem_id if active_problem else "global"

        # Stage 1: Sanitize display username (replace unsafe/weird nicknames with None -> JSON null)
        safe_name = sanitize_username(comment.author_name)

        # Stage 1b: signs of self-harm never reach the air; a human sees them first, even if the text is also crude
        lowered = normalize_for_shield(comment.raw_text).lower()
        if is_wellbeing_risk(lowered, strip_vietnamese_diacritics(lowered)):
            self.enqueue_for_mentor(
                raw_question=comment.raw_text,
                reason="urgent_wellbeing",
                author_ref=safe_name or comment.user_id,
                comment_id=comment.comment_id,
                problem_id=problem_id,
                urgent=True,
            )
            elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
            return TriagedComment(
                raw=comment,
                classification=TriageClassification(
                    intent="CHITCHAT", is_safe=False, safe_username=safe_name, social_kind="wellbeing"
                ),
                triage_latency_ms=round(elapsed_ms, 3),
            )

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

        poll_open = poll_accepting_votes and not self._poll_locked.get(problem_id, False)
        # "em nghĩ A đúng mà": a vote while the poll is open, a claim to grade once it is not
        pushed = parse_pushed_claim(comment.raw_text) if active_problem is not None else None
        if vote_opt is not None and (poll_open or pushed is None):
            if poll_open:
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

        # Stage 3b: an answer check is always a question for the verifier, whatever its length
        claim = (parse_answer_claim(comment.raw_text) or pushed) if active_problem is not None else None
        if claim is not None:
            question = claim.question()
            self._merge_into_cluster(
                problem_id=problem_id,
                comment=comment,
                sanitized_question=question,
                safe_username=safe_name,
                referenced_step_id=None,
                exact_signature=f"claim:{question}",
            )
            elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
            return TriagedComment(
                raw=comment,
                classification=TriageClassification(
                    intent="STEP_QUESTION",
                    is_safe=True,
                    sanitized_question=question,
                    safe_username=safe_name,
                ),
                triage_latency_ms=round(elapsed_ms, 3),
            )

        deacc = strip_vietnamese_diacritics(normalize_for_shield(comment.raw_text).lower())

        # Stage 3c: a plain question about one solution step; the aired text is rebuilt, never the raw comment
        steps = set(_STEP_REF_RE.findall(deacc))
        if (
            active_problem is not None
            and len(steps) == 1
            and len(deacc.split()) <= 30
            and _STEP_WHY_RE.search(deacc)
            and not _STEP_NOT_RULE_RE.search(deacc)
            and (step_id := f"s{min(steps)}") in {s.step_id for s in active_problem.verified_steps}
        ):
            question = f"Vì sao ở bước {min(steps)} lại làm như vậy?"
            self._merge_into_cluster(
                problem_id=problem_id,
                comment=comment,
                sanitized_question=question,
                safe_username=safe_name,
                referenced_step_id=step_id,
                exact_signature=f"step:{step_id}",
            )
            elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
            return TriagedComment(
                raw=comment,
                classification=TriageClassification(
                    intent="STEP_QUESTION",
                    is_safe=True,
                    sanitized_question=question,
                    safe_username=safe_name,
                    referenced_step_id=step_id,
                ),
                triage_latency_ms=round(elapsed_ms, 3),
            )

        # Stage 3d: greetings, thanks, "lost you"... are recognised by rule and never cost an LLM call
        social = classify_social(deacc)
        if social is not None:
            elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
            return TriagedComment(
                raw=comment,
                classification=TriageClassification(
                    intent="CHITCHAT", is_safe=True, safe_username=safe_name, social_kind=social
                ),
                triage_latency_ms=round(elapsed_ms, 3),
            )

        # Stage 4: Short benign chitchat filter (e.g. "chào thầy ạ", "hay quá thầy ơi")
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

        return None

    def _finish_with_llm(
        self,
        comment: RawChatComment,
        llm_analysis: LLMCommentAnalysis,
        active_problem: Optional[PreVerifiedProblem],
        start_ns: int,
    ) -> TriagedComment:
        problem_id = active_problem.problem_id if active_problem else "global"
        safe_name = sanitize_username(comment.author_name)
        reason_text = llm_analysis.rejection_reason or ""

        # Stage 5b: a classifier outage is not a troll: keep it off air and let a mentor look at it
        if not llm_analysis.is_safe and reason_text.startswith("llm_unavailable"):
            self.enqueue_for_mentor(
                raw_question=comment.raw_text,
                reason=reason_text,
                author_ref=safe_name or comment.user_id,
                comment_id=comment.comment_id,
                problem_id=problem_id,
            )
            elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
            return TriagedComment(
                raw=comment,
                classification=TriageClassification(
                    intent="CHITCHAT",
                    is_safe=False,
                    safe_username=safe_name,
                    rejection_reason=reason_text,
                    confidence=0.0,
                ),
                triage_latency_ms=round(elapsed_ms, 3),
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
        """Rules first, in arrival order (so votes never wait on the LLM), then classify the rest.

        Repeated texts reuse the cached label. The rest goes out in `llm_adapter.batch_size` chunks,
        `LLM_CONCURRENCY` at a time, within the budget and one deadline for the whole batch.
        """
        start_ns = time.perf_counter_ns()
        results = [self._triage_by_rules(cmt, active_problem, poll_accepting_votes) for cmt in comments]
        problem_id = active_problem.problem_id if active_problem else "global"
        keys = {
            i: (problem_id, " ".join(normalize_for_shield(comments[i].raw_text).lower().split()))
            for i, done in enumerate(results)
            if done is None
        }
        analyses = {key: self._classify_cache[key] for key in keys.values() if key in self._classify_cache}
        pending = {key: comments[i].raw_text for i, key in keys.items() if key not in analyses}
        slots = asyncio.Semaphore(LLM_CONCURRENCY)

        async def _classify(chunk: list[tuple[str, str]]) -> None:
            async with slots:
                if self.llm_budget is not None and not self.llm_budget.take(generation=False):
                    analyses.update((key, _llm_unavailable("budget")) for key in chunk)
                    return
                try:
                    found = await self.llm_adapter.classify_batch(
                        [normalize_for_shield(pending[key]) for key in chunk],
                        active_problem=active_problem,
                    )
                except Exception as exc:  # noqa: BLE001 - provider failure must not stop ingestion
                    analyses.update((key, _llm_unavailable(type(exc).__name__)) for key in chunk)
                    return
                if len(found) != len(chunk):
                    found = [None] * len(chunk)
                for key, analysis in zip(chunk, found):
                    if analysis is None or (analysis.rejection_reason or "").startswith("llm_unavailable"):
                        analyses[key] = analysis or _llm_unavailable("not classified")
                        continue
                    analyses[key] = self._classify_cache[key] = analysis
                    if len(self._classify_cache) > CLASSIFY_CACHE_SIZE:
                        del self._classify_cache[next(iter(self._classify_cache))]

        order = list(pending)
        size = max(1, self.llm_adapter.batch_size)
        tasks = [asyncio.ensure_future(_classify(order[n : n + size])) for n in range(0, len(order), size)]
        if tasks:
            try:
                await self.clock.wait_for(asyncio.wait(tasks), timeout=self.llm_deadline_sec)
            except asyncio.TimeoutError:
                pass
            finally:
                late = [t for t in tasks if not t.done()]
                for task in late:
                    task.cancel()
                await asyncio.gather(*late, return_exceptions=True)
        for i, key in keys.items():
            analysis = analyses.get(key) or _llm_unavailable("deadline")
            results[i] = self._finish_with_llm(comments[i], analysis, active_problem, start_ns)
        return results  # type: ignore[return-value]

    def _merge_into_cluster(
        self,
        problem_id: str,
        comment: RawChatComment,
        sanitized_question: str,
        safe_username: Optional[str],
        referenced_step_id: Optional[str],
        exact_signature: Optional[str] = None,
    ) -> CommentCluster:
        """Group semantically equivalent questions within a 90-second sliding window."""
        sig, tokens = build_question_signature(
            question_text=sanitized_question,
            referenced_step_id=referenced_step_id,
        )
        if exact_signature is not None:
            # Two different answers must never merge, so no fuzzy token matching.
            sig, tokens = exact_signature, frozenset()
        now_ms = comment.timestamp_ms

        best_cluster: Optional[CommentCluster] = None
        best_sim = 0.0

        for cid, existing in self._clusters.items():
            if existing.problem_id != problem_id:
                continue
            if existing.status == "SKIPPED":
                continue
            # An answered question stays answered for the whole problem: asked again, it must not air twice.
            if existing.status != "ANSWERED" and abs(now_ms - existing.last_seen_ms) > self.cluster_window_ms:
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

    def get_all_clusters(self) -> list[CommentCluster]:
        """Copies of every cluster, any problem and status."""
        return [c.model_copy(deep=True) for c in self._clusters.values()]

    def find_cluster(self, comment_id: str) -> Optional[CommentCluster]:
        return next((c for c in self._clusters.values() if comment_id in c.comment_ids), None)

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
