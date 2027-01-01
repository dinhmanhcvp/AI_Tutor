"""Post-session artifacts (MASTER_ARCHITECTURE 5.4): trace.jsonl, analytics.json, recap md/html."""

from __future__ import annotations

import hashlib
import hmac
import html
import json
import logging
import os
import re
import secrets
import string
import tempfile
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from app.adapters.stage.base import BaseStageSink
from app.core.clock import Clock
from app.core.stream_harness import SessionSummary
from app.schemas.comment import CommentCluster, RawChatComment, TriageClassification
from app.schemas.problem import PreVerifiedProblem
from app.schemas.timeline import TimelineBlock
from app.schemas.ws_events import WSEventType

logger = logging.getLogger(__name__)

NO_DATA = "chưa có dữ liệu"
_NAME_KEYS = {"author_name", "safe_username", "safe_usernames", "raw_author_name", "user_id", "author_ref"}


_PUNCT = string.punctuation + "“”‘’…"


def _name_key(text: str) -> str:
    return " ".join(text.casefold().split()).strip(_PUNCT)


class RecordingStageSink(BaseStageSink):
    """Wraps a stage sink and appends every call/callback to a trace.jsonl file."""

    def __init__(self, inner: BaseStageSink, trace_path: Path | str, clock: Clock) -> None:
        super().__init__()
        self.inner = inner
        self.trace_path = Path(trace_path)
        self.clock = clock
        self.write_errors = 0
        self._salt = secrets.token_bytes(16)  # never written out, so hashes are per-session only
        self._names: dict[str, str] = {}
        self._max_words = 1
        inner.set_playback_finished_callback(self._finished)

    def _hash(self, value: str) -> str:
        digest = hmac.new(self._salt, value.encode("utf-8", "replace"), hashlib.sha256)
        return "anon_" + digest.hexdigest()[:16]

    def _learn(self, value: Any) -> None:
        for item in value if isinstance(value, (list, tuple)) else [value]:
            if isinstance(item, str) and item:
                key = _name_key(item)
                # shortcut: names under 3 chars are not searched for inside free text (would mangle words).
                if len(key) >= 3:
                    self._names[key] = self._hash(item)
                    self._max_words = max(self._max_words, min(len(key.split()), 8))

    def _collect(self, data: Any) -> None:
        if isinstance(data, dict):
            for key, value in data.items():
                if key in _NAME_KEYS:
                    self._learn(value)
                self._collect(value)
        elif isinstance(data, list):
            for value in data:
                self._collect(value)

    def _scrub(self, data: Any, key: str = "") -> Any:
        if isinstance(data, dict):
            return {k: self._scrub(v, k) for k, v in data.items()}
        if isinstance(data, list):
            return [self._scrub(v, key) for v in data]
        if not isinstance(data, str):
            return data
        if key in _NAME_KEYS:
            return self._hash(data)
        # Word-span lookup, not one regex per name: this runs on the broadcast loop with thousands of viewers.
        parts = re.split(r"(\s+)", data)
        out: list[str] = []
        i = 0
        while i < len(parts):
            for words in range(min(self._max_words, (len(parts) - i + 1) // 2), 0, -1):
                span = "".join(parts[i : i + 2 * words - 1])
                digest = self._names.get(_name_key(span))
                if digest:
                    out.append(span.replace(span.strip(_PUNCT), digest))
                    i += 2 * words - 1
                    break
            else:
                out.append(parts[i])
                i += 1
        return "".join(out)

    def _record(self, kind: str, data: Any) -> None:
        try:
            plain = json.loads(json.dumps(data, default=_plain))
            self._collect(plain)
            line = json.dumps(
                {"ts_ms": self.clock.now_ms(), "kind": kind, "data": self._scrub(plain)}, ensure_ascii=False
            )
            self.trace_path.parent.mkdir(parents=True, exist_ok=True)
            with self.trace_path.open("a", encoding="utf-8", errors="replace") as handle:
                handle.write(line + "\n")
        except Exception:  # tracing must never stop the broadcast
            self.write_errors += 1
            logger.warning("trace write failed", exc_info=True)

    def record_comment(self, raw: RawChatComment, classification: TriageClassification) -> None:
        """Log a raw comment together with its filter result."""
        self._record("comment", {"raw": raw, "classification": classification})

    def record(self, kind: str, data: Any) -> None:
        """Log any other event (e.g. a SymPy verification result)."""
        self._record(kind, data)

    def _finished(self, block_id: str) -> None:
        self._record("playback_finished", {"block_id": block_id})
        self._emit_finished(block_id)

    async def push_block(self, block: TimelineBlock) -> None:
        self._record("push_block", block)
        await self.inner.push_block(block)

    async def push_event(self, event: WSEventType, payload: dict[str, Any]) -> None:
        self._record("push_event", {"event": event, "payload": payload})
        await self.inner.push_event(event, payload)

    async def mute(self) -> None:
        self._record("mute", {})
        await self.inner.mute()

    async def close(self) -> None:
        self._record("close", {})
        await self.inner.close()


def _plain(obj: Any) -> Any:
    return obj.model_dump(mode="json") if hasattr(obj, "model_dump") else str(obj)


def _write_atomic(path: Path, text: str) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", errors="replace") as handle:
            handle.write(text)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _md(text: str) -> str:
    """Neutralise HTML and Markdown links/images in viewer-supplied text."""
    return re.sub(r"([\\`*_\[\]()!#|])", r"\\\1", html.escape(" ".join(text.split()), quote=False))


def _trap_rates(summary: SessionSummary, problem: PreVerifiedProblem) -> tuple[int, Optional[float]]:
    snap = summary.poll_snapshots.get(problem.problem_id)
    if snap is None or snap.total_votes <= 0:
        return 0, None
    return snap.total_votes, round(100 * snap.counts.get(problem.trap_option, 0) / snap.total_votes, 1)


def export_session(
    summary: SessionSummary,
    problems: Sequence[PreVerifiedProblem],
    clusters: Sequence[CommentCluster],
    out_dir: Path | str,
    cost: Optional[Mapping[str, Any] | float] = None,
) -> Path:
    """Write analytics.json and recap_lead_magnet.md/.html; return the session directory."""
    safe_id = re.sub(r"[^A-Za-z0-9_-]", "_", summary.session_id)[:64]
    target = Path(out_dir) / f"session_{safe_id}"
    target.mkdir(parents=True, exist_ok=True)

    top = sorted(clusters, key=lambda c: c.ask_count, reverse=True)
    top = [c for c in top if c.status != "SKIPPED"][:10]  # operator-skipped questions stay unpublished

    questions = []
    md = ["# Tổng kết buổi live"]
    body = ["<h1>Tổng kết buổi live</h1>"]
    for number, problem in enumerate(problems, start=1):
        voters, rate = _trap_rates(summary, problem)
        questions.append(
            {"problem_id": problem.problem_id, "voters": voters, "trap_option": problem.trap_option,
             "trap_rate_percent": rate}
        )
        if not problem.verified:
            continue
        shown = NO_DATA if rate is None else f"{rate}% trong {voters} người bầu chọn {problem.trap_option}"
        options = sorted(problem.options.items())
        md += [f"## Câu {number}", f"$$\n{problem.statement_latex}\n$$"]
        md += [f"- **{key}.** ${value}$" for key, value in options]
        md += ["### Lời giải"]
        md += [f"{i}. {s.key_point}: ${s.latex}$" for i, s in enumerate(problem.verified_steps, start=1)]
        md += [f"**Đáp án: {problem.correct_option}**", "### Cảnh báo bẫy thi",
               f"Tỷ lệ mắc bẫy: {shown}.", problem.trap_explanation]

        e = html.escape
        math = lambda latex: f'<span class="math">{e(latex)}</span>'
        body.append(f"<section><h2>Câu {number}</h2><p>{math(problem.statement_latex)}</p><ul>")
        body += [f"<li><b>{key}.</b> {math(value)}</li>" for key, value in options]
        body.append("</ul><h3>Lời giải</h3><ol>")
        body += [f"<li>{e(s.key_point)}: {math(s.latex)}</li>" for s in problem.verified_steps]
        body.append(
            f"</ol><p><b>Đáp án: {problem.correct_option}</b></p><h3>Cảnh báo bẫy thi</h3>"
            f"<p>Tỷ lệ mắc bẫy: {e(shown)}.</p><p>{e(problem.trap_explanation)}</p></section>"
        )

    if top:
        md.append("## Câu hỏi được hỏi nhiều nhất")
        md += [f"- {_md(c.canonical_question)} ({c.ask_count} lượt)" for c in top]
        body.append("<h2>Câu hỏi được hỏi nhiều nhất</h2><ul>")
        body += [f"<li>{html.escape(c.canonical_question)} ({c.ask_count} lượt)</li>" for c in top]
        body.append("</ul>")

    analytics = {
        "session_id": summary.session_id,
        "total_votes": sum(q["voters"] for q in questions),  # vote count across questions, not unique people
        "questions": questions,
        "top_question_clusters": [
            {"problem_id": c.problem_id, "question": c.canonical_question, "ask_count": c.ask_count,
             "status": c.status}
            for c in top
        ],
        "total_dead_air_ms": summary.total_dead_air_ms,
        "max_silence_ms": summary.max_silence_ms,
        "api_cost": cost,
    }
    page = (
        '<!DOCTYPE html>\n<html lang="vi"><head><meta charset="utf-8">'
        '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; style-src \'unsafe-inline\'">'
        '<meta name="viewport" content="width=device-width, initial-scale=1"><title>Tổng kết buổi live</title>'
        "<style>body{font-family:serif;max-width:48rem;margin:2rem auto;padding:0 1rem;line-height:1.5}"
        "@media print{body{max-width:none;margin:0;font-size:11pt}section{break-inside:avoid}}</style>"
        "</head><body>\n" + "\n".join(body) + "\n</body></html>\n"
    )
    _write_atomic(target / "analytics.json", json.dumps(analytics, ensure_ascii=False, indent=2, default=_plain))
    _write_atomic(target / "recap_lead_magnet.md", "\n\n".join(md) + "\n")
    _write_atomic(target / "recap_lead_magnet.html", page)
    return target
