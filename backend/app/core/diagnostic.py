"""Deterministic 3-question mini-diagnostic for /check (no LLM)."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from app.schemas.problem import DiagnosticQuestion, OptionKey, PreVerifiedProblem

QUESTION_COUNT = 3


class DiagnosticUnavailable(LookupError):
    """The problem has no usable diagnostic; the message is safe to show."""


def get_questions(problems: Sequence[PreVerifiedProblem], problem_id: str) -> list[DiagnosticQuestion]:
    problem = next((p for p in problems if p.problem_id == problem_id), None)
    if problem is None:
        raise DiagnosticUnavailable("Không có đề này.")
    if not problem.verified:
        raise DiagnosticUnavailable("Đề này chưa được kiểm chứng.")
    found = len(problem.diagnostic_questions)
    if found < QUESTION_COUNT:
        raise DiagnosticUnavailable(f"Đề này mới có {found}/{QUESTION_COUNT} câu chẩn đoán.")
    return problem.diagnostic_questions[:QUESTION_COUNT]


def public_view(question: DiagnosticQuestion) -> dict[str, Any]:
    return {
        "diag_id": question.diag_id,
        "statement_latex": question.statement_latex,
        "options": dict(sorted(question.options.items())),
    }


def grade(questions: Sequence[DiagnosticQuestion], answers: Mapping[str, OptionKey]) -> dict[str, Any]:
    """Raises ValueError unless every question is answered exactly once."""
    if set(answers) != {q.diag_id for q in questions}:
        raise ValueError("Cần trả lời đúng các câu đã cho.")
    results: list[dict[str, Any]] = []
    for question in questions:
        correct = answers[question.diag_id] == question.correct_option
        result: dict[str, Any] = {"diag_id": question.diag_id, "correct": correct}
        if not correct:
            result["misconception_note"] = question.misconception_note
        results.append(result)
    return {"score": sum(r["correct"] for r in results), "total": len(results), "results": results}
