import asyncio
import json
from pathlib import Path

from app.adapters.stage.base import BaseStageSink
from app.core.clock import VirtualClock
from app.core.report_generator import NO_DATA, RecordingStageSink, export_session
from app.core.stream_harness import SessionSummary
from app.schemas.comment import CommentCluster, PollStateSnapshot, RawChatComment, TriageClassification
from app.schemas.problem import ProblemBank

BANK = Path(__file__).resolve().parents[1] / "data" / "problem_bank_sample.json"
PROBLEMS = ProblemBank.model_validate_json(BANK.read_text(encoding="utf-8")).problems


class Inner(BaseStageSink):
    def __init__(self):
        super().__init__()
        self.calls = []

    async def push_block(self, block):
        self.calls.append("block")
        self._emit_finished("b1")

    async def push_event(self, event, payload):
        self.calls.append(("event", payload))

    async def mute(self):
        self.calls.append("mute")

    async def close(self):
        self.calls.append("close")


class Block:
    def model_dump(self, mode):
        return {"block_id": "b1", "text": "Bạn Nguyễn Văn An hỏi"}


def _drive(sink, done):
    async def main():
        sink.set_playback_finished_callback(done.append)
        sink.record_comment(
            RawChatComment(comment_id="c1", user_id="uid-42", author_name="Nguyễn Văn An", raw_text="B", timestamp_ms=1),
            TriageClassification(intent="POLL_VOTE", is_safe=True, vote_option="B", safe_username="An Nguyễn"),
        )
        await sink.push_block(Block())
        await sink.push_event("POLL", {"clusters": [{"safe_usernames": ["Trần Bình"]}]})
        await sink.mute()
        await sink.close()

    asyncio.run(main())


def test_sink_forwards_records_and_hashes_names(tmp_path):
    inner, done = Inner(), []
    path = tmp_path / "trace.jsonl"
    _drive(RecordingStageSink(inner, path, VirtualClock(5)), done)
    text = path.read_text(encoding="utf-8")
    for secret in ("Nguyễn Văn An", "An Nguyễn", "uid-42", "Trần Bình"):
        assert secret not in text
    kinds = [json.loads(line)["kind"] for line in text.splitlines()]
    assert kinds == ["comment", "push_block", "playback_finished", "push_event", "mute", "close"]
    assert done == ["b1"] and len(inner.calls) == 4
    assert inner.calls[1][1]["clusters"][0]["safe_usernames"] == ["Trần Bình"]


def test_salt_differs_per_session(tmp_path):
    a = RecordingStageSink(Inner(), tmp_path / "a", VirtualClock())
    b = RecordingStageSink(Inner(), tmp_path / "b", VirtualClock())
    assert a._hash("An") != b._hash("An")


def test_disk_error_does_not_stop_broadcast(tmp_path):
    inner, done = Inner(), []
    sink = RecordingStageSink(inner, tmp_path, VirtualClock())  # a directory: every write fails
    _drive(sink, done)
    assert done == ["b1"] and sink.write_errors == 6 and len(inner.calls) == 4


def _summary(session_id, polls):
    return SessionSummary(session_id, 1, 1.0, 1.0, [], 0, 0, 0, 0, 0, 10, 20, 0, poll_snapshots=polls)


def test_export_rates_and_escaping(tmp_path):
    problem = PROBLEMS[0]
    counts = {k: 0 for k in "ABCD"}
    counts[problem.trap_option] = 1
    counts[problem.correct_option] = 3
    snap = PollStateSnapshot(problem_id=problem.problem_id, counts=counts,
                             percentages={k: 0.0 for k in "ABCD"}, total_votes=4, remaining_sec=0)
    evil = "<script>alert(1)</script> ![x](http://evil/p.png)"
    cluster = CommentCluster(cluster_id="k", problem_id=problem.problem_id, canonical_question=evil,
                             normalized_signature="s", ask_count=7, first_seen_ms=0, last_seen_ms=0)
    out = export_session(_summary("../x", {problem.problem_id: snap}), [problem], [cluster], tmp_path, 0.5)
    assert out.parent == tmp_path and out.name == "session____x"
    data = json.loads((out / "analytics.json").read_text(encoding="utf-8"))
    assert data["questions"][0]["trap_rate_percent"] == 25.0 and data["total_votes"] == 4
    assert data["api_cost"] == 0.5 and data["total_dead_air_ms"] == 20
    assert data["top_question_clusters"][0]["ask_count"] == 7
    page = (out / "recap_lead_magnet.html").read_text(encoding="utf-8")
    assert "<script" not in page and "&lt;script&gt;" in page
    assert "@media print" in page and 'class="math"' in page and "src=" not in page and "<link" not in page
    md = (out / "recap_lead_magnet.md").read_text(encoding="utf-8")
    assert "<script" not in md and "![x](" not in md and "25.0%" in md
    assert not list(out.glob("*.tmp"))


def test_no_votes_says_no_data(tmp_path):
    out = export_session(_summary("s1", {}), PROBLEMS[:1], [], tmp_path)
    data = json.loads((out / "analytics.json").read_text(encoding="utf-8"))
    assert data["questions"][0]["trap_rate_percent"] is None
    for name in ("recap_lead_magnet.md", "recap_lead_magnet.html"):
        text = (out / name).read_text(encoding="utf-8")
        assert NO_DATA in text and "0%" not in text.split("<body>")[-1].split("Tỷ lệ mắc bẫy")[-1][:40]
