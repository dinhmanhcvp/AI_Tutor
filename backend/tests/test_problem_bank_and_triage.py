"""Tests verifying problem_bank_sample.json integrity, SymPy step verification, vote dedupe, clustering, and SQLite queues."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from app.core.comment_triage import CommentTriageEngine, parse_poll_vote
from app.schemas.comment import RawChatComment
from app.schemas.problem import ProblemBank
from app.tools.math_tts_normalizer import FORBIDDEN_LATEX_CHARS, normalize_vietnamese_math_tts
from app.tools.sympy_sandbox import SymPySandboxTool
from app.tools.whiteboard_tools import (
    board_highlight_region,
    board_pin_comment_cluster,
    board_render_step,
    board_set_problem,
    board_update_poll,
    get_whiteboard_tool_schemas,
)

FORBIDDEN_CHARS = ("\\", "$", "^", "{", "}")


def test_problem_bank_has_5_verified_problems_and_all_steps_pass_sympy(
    sample_problem_bank: ProblemBank,
    sympy_sandbox: SymPySandboxTool,
) -> None:
    assert len(sample_problem_bank.problems) == 5
    for problem in sample_problem_bank.problems:
        assert problem.verified is True
        assert len(problem.diagnostic_questions) == 3

        # Ensure TTS normalizer handles every statement and step cleanly with 0 LaTeX leaks
        spoken_stmt = normalize_vietnamese_math_tts(problem.statement_latex)
        for ch in FORBIDDEN_CHARS:
            assert ch not in spoken_stmt

        # Choose primary variable ('m' for parameter problems checking m, else 'x')
        for step in problem.verified_steps:
            var = "m" if "solveset(" in step.sympy_check and ", m," in step.sympy_check else "x"
            check_res = sympy_sandbox.verify_sympy_check(step.sympy_check, variable=var)
            assert check_res.error is None, (
                f"Problem {problem.problem_id} step {step.step_id} errored: {check_res.error}"
            )
            assert check_res.verified is True, (
                f"Problem {problem.problem_id} step {step.step_id} failed SymPy check: {step.sympy_check}"
            )

            spoken_step = normalize_vietnamese_math_tts(step.latex)
            for ch in FORBIDDEN_CHARS:
                assert ch not in spoken_step


def test_poll_vote_variants_and_per_user_deduplication(sample_problem_bank: ProblemBank) -> None:
    problem = sample_problem_bank.problems[0]
    engine = CommentTriageEngine(sqlite_db_path=":memory:")
    try:
        raw_votes = [
            RawChatComment(comment_id="v1", user_id="u1", author_name="An", raw_text="A", timestamp_ms=1000),
            RawChatComment(comment_id="v2", user_id="u2", author_name="Bình", raw_text="b", timestamp_ms=1200),
            RawChatComment(comment_id="v3", user_id="u3", author_name="Chi", raw_text="em chon C", timestamp_ms=1400),
            RawChatComment(comment_id="v4", user_id="u4", author_name="Dũng", raw_text="cau 1 D nha thay", timestamp_ms=1600),
            RawChatComment(comment_id="v5", user_id="u5", author_name="Hà", raw_text="D??", timestamp_ms=1800),
            # User u1 changes mind from A -> B: must overwrite u1's previous vote!
            RawChatComment(comment_id="v6", user_id="u1", author_name="An", raw_text="chốt B nha thầy", timestamp_ms=2500),
        ]
        results = asyncio.run(engine.triage_batch(raw_votes, active_problem=problem))
        assert all(r.classification.intent == "POLL_VOTE" for r in results)

        snapshot = engine.get_poll_snapshot(problem.problem_id, remaining_sec=25)
        assert snapshot.total_votes == 5
        assert snapshot.counts == {"A": 0, "B": 2, "C": 1, "D": 2}
    finally:
        engine.close()


def test_semantic_clustering_90s_window_and_max_2_safe_usernames(
    sample_problem_bank: ProblemBank,
) -> None:
    problem = sample_problem_bank.problems[0]
    engine = CommentTriageEngine(sqlite_db_path=":memory:", cluster_window_sec=90)
    try:
        comments = [
            RawChatComment(
                comment_id="q1",
                user_id="s1",
                author_name="nick_vcl_xau",  # Unsafe nickname -> must become None (null)
                raw_text="sao bước 2 đổi dấu ạ?",
                timestamp_ms=10_000,
            ),
            RawChatComment(
                comment_id="q2",
                user_id="s2",
                author_name="Lan Hương",
                raw_text="thầy ơi ở bước 2 tại sao lại đổi dấu thế ạ?",
                timestamp_ms=25_000,
            ),
            RawChatComment(
                comment_id="q3",
                user_id="s3",
                author_name="Quốc Bảo",
                raw_text="vì sao bước 2 chuyển vế đổi dấu vậy thầy?",
                timestamp_ms=40_000,
            ),
        ]
        asyncio.run(engine.triage_batch(comments, active_problem=problem))
        clusters = engine.get_top_question_clusters(problem.problem_id, limit=5)

        assert len(clusters) == 1
        top = clusters[0]
        assert top.ask_count == 3
        assert len(top.safe_usernames) == 2
        assert top.safe_usernames[0] is None
        assert top.safe_usernames[1] == "Lan Hương"
    finally:
        engine.close()


def test_sqlite_mentor_queue_persistence_and_whiteboard_tools(tmp_path: Path) -> None:
    db_file = tmp_path / "test_tutor.sqlite3"
    captured = []
    engine = CommentTriageEngine(
        sqlite_db_path=db_file,
        on_mentor_enqueued=lambda item: captured.append(item),
    )
    try:
        entry = engine.enqueue_for_mentor(
            raw_question="Thầy tính tích phân từ 0 đến pi của sin(x)*e^x giúp em với",
            reason="Off-topic calculus outside Grade 9 curriculum",
            author_ref="user_calc_99",
            problem_id="math9_sqrt_01",
        )
        assert entry.status == "OPEN"
        assert len(captured) == 1
        assert len(engine.get_mentor_queue()) == 1
    finally:
        engine.close()

    # Verify whiteboard tool builders and function-calling schemas
    schemas = get_whiteboard_tool_schemas()
    assert len(schemas) == 6
    actions = [
        board_set_problem("p1", "x=1", {"A": "1", "B": "2", "C": "3", "D": "4"}),
        board_render_step("s1", "x=1", annotation="Bước 1", color="blue", offset_ms=200),
        board_highlight_region("s1", style="laser_red", label="Chú ý", offset_ms=800),
        board_update_poll({"A": 3, "B": 7, "C": 0, "D": 1}, 11, 15, reveal_correct="B", trap_option="A"),
        board_pin_comment_cluster("Sao bước 2 đổi dấu ạ?", 3, [None, "Lan Hương"]),
    ]
    assert [a.tool for a in actions] == [
        "board_set_problem",
        "board_render_step",
        "board_highlight_region",
        "board_update_poll",
        "board_pin_comment_cluster",
    ]


def test_parse_poll_vote_rejects_negations_and_questions_while_keeping_valid_votes(
    sample_problem_bank: ProblemBank,
) -> None:
    """Round 2 Bug #4 regression: negated or interrogative sentences mentioning A/B/C/D must return None."""
    non_votes = (
        "em không chọn A đâu, sai rồi",
        "đáp án A sai phải không thầy",
        "đáp án A đúng không thầy?",
        "không phải câu B đâu ạ",
        "đừng chọn C nha",
        "A hay B vậy thầy",
        "câu D bị loại rồi",
    )
    for text in non_votes:
        assert parse_poll_vote(text) is None, f"False vote parsed from: {text!r}"

    valid_votes = (
        ("em chọn B", "B"),
        ("B ạ", "B"),
        ("đáp án C ạ", "C"),
        ("chốt D nha thầy", "D"),
        ("A", "A"),
        ("D??", "D"),
    )
    for text, expected in valid_votes:
        assert parse_poll_vote(text) == expected, f"Missed valid vote: {text!r}"

    # Verify end-to-end through CommentTriageEngine that negated/question comments do not add poll votes
    problem = sample_problem_bank.problems[0]
    engine = CommentTriageEngine(sqlite_db_path=":memory:")
    try:
        batch = [
            RawChatComment(
                comment_id=f"nv_{idx}",
                user_id=f"u_nv_{idx}",
                author_name="Hoàng Long",
                raw_text=txt,
                timestamp_ms=1000 + idx * 100,
            )
            for idx, txt in enumerate(non_votes, start=1)
        ]
        results = asyncio.run(engine.triage_batch(batch, active_problem=problem, poll_accepting_votes=True))
        assert all(r.classification.intent != "POLL_VOTE" for r in results)
        assert engine.get_poll_snapshot(problem.problem_id).total_votes == 0
    finally:
        engine.close()


def test_parse_poll_vote_natural_votes_with_lead_in_and_tail() -> None:
    """core-p2-votes: natural votes with lead-in / tail must be counted."""
    votes = (
        ("câu này em chọn C ạ", "C"),
        ("bài này đáp án B", "B"),
        ("e chọn b", "B"),
        ("mình chọn A nha mọi người", "A"),
        ("chọn B ạ vì x=5", "B"),
        ("B nha các bạn", "B"),
        ("em nghĩ đáp án là C", "C"),
        ("đáp án: C", "C"),
        ("C 100%", "C"),
        ("B đi thầy", "B"),
        ("mình chọn D", "D"),
        ("chốt C nha cô", "C"),
        ("Dạ em chọn A", "A"),
        ("chọn C nhé các bạn", "C"),
        ("theo mình đáp án là B", "B"),
        ("e chọn d ạ", "D"),
        ("A nha thầy ơi", "A"),
        ("câu 3 em chọn D vì x=2", "D"),
        ("phương án C nhé", "C"),
        ("em khoanh D", "D"),
        ("vote B", "B"),
        ("mình nghĩ đáp án C", "C"),
    )
    for text, expected in votes:
        assert parse_poll_vote(text) == expected, f"Missed valid vote: {text!r}"


def test_parse_poll_vote_rejects_ambiguous_others_and_geometry() -> None:
    """core-p2-votes: miscounting is worse than missing; these must all be None."""
    non_votes = (
        "tam giác ABC cân tại A",
        "tam giác ABC",
        "điểm A nằm trên đường tròn",
        "điểm B thuộc đoạn AC",
        "bạn An chọn A kìa",
        "ai chọn A vậy",
        "bạn Nam chọn C",
        "Lan chọn D đó",
        "cả lớp chọn B hết rồi",
        "em chọn A hoặc B",
        "chọn A rồi đổi sang B",
        "mình chọn A và B",
        "A = 5 thì sao",
        "em không chọn B",
        "chọn B không ạ",
        "nếu chọn A thì sao",
        "góc A bằng 60 độ",
        "so sánh A với B",
    )
    for text in non_votes:
        assert parse_poll_vote(text) is None, f"False vote parsed from: {text!r}"


@pytest.mark.parametrize("text, vote", [
    ("em ra a", "A"), ("Em ra b", "B"), ("ra c", "C"), ("mình cũng ra d", "D"), ("dạ em ra a thầy ơi", "A"),
    ("em ra ạ", None), ("em ra ngoài a", None), ("anh em ra a", None), ("bạn An ra a", None), ("em ra a = 2", None),
])
def test_my_result_is_a_vote_but_leaving_or_someone_else_is_not(text, vote):
    assert parse_poll_vote(text) == vote
