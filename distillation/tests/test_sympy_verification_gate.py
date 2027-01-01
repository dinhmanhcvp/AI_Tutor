"""Stage 5 SymPy gate, 30 s self-correction lookahead and quarantine."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from distillation.backend_bridge import PreVerifiedProblem, VerifiedStep, get_default_sandbox
from distillation.config import DistillationSettings
from distillation.schemas.aligned import AlignedChunk
from distillation.schemas.distilled import MisconceptionNode
from distillation.schemas.extraction import (
    ExtractionStageOutput,
    IsomorphicProblemCandidate,
    MathStepClaim,
    MisconceptionCandidate,
)
from distillation.schemas.raw import TranscriptSegment
from distillation.stages.base import PipelineContext
from distillation.stages.s5_verify_sanitize import MathGate, VerifySanitizeStage, is_correction
from distillation.state_db import StateDB

RIGHT = "solveset(x**2 - 5*x + 6, x, S.Reals) == FiniteSet(2, 3)"
WRONG = "solveset(x**2 - 5*x + 6, x, S.Reals) == FiniteSet(-2, -3)"


def claim(claim_id: str, at: float, check: str, group: str = "g", latex: str = "x^2-5x+6=0") -> MathStepClaim:
    return MathStepClaim(
        claim_id=claim_id, chunk_id="ch", timestamp_sec=at, group_key=group, latex=latex, sympy_check=check
    )


def speech(at: float, text: str) -> AlignedChunk:
    return AlignedChunk(
        chunk_id="ch", job_id="j", keyframe_id="k", window_start_sec=0, window_end_sec=99, keyframe_timestamp_sec=0,
        transcript_segments=[TranscriptSegment(start_sec=at, end_sec=at + 2, text=text)],
    )  # fmt: skip


def problem(problem_id="p", checks=(RIGHT,), options=None, sources=()) -> IsomorphicProblemCandidate:
    options = options or ["x = 2 hoặc x = 3", "x = -2; x = -3", "1 nghiệm (x = 2)", "Vô nghiệm"]
    return IsomorphicProblemCandidate(
        source_claim_ids=list(sources),
        problem=PreVerifiedProblem(
            problem_id=problem_id, subject="Toán", topic_tag="pt", difficulty="easy", verified=True,
            statement_latex="x^2-5x+6=0", options=dict(zip("ABCD", options)), correct_option="A", trap_option="B",
            trap_explanation="nhầm dấu",
            verified_steps=[
                VerifiedStep(step_id=f"s{i}", latex="x", sympy_check=c, key_point="k") for i, c in enumerate(checks)
            ],
        ),
    )  # fmt: skip


def misconception(check: str, sources=()) -> MisconceptionCandidate:
    return MisconceptionCandidate(
        counterexample_check=check, source_claim_ids=list(sources),
        node=MisconceptionNode(
            node_id="m", subject="Toán", topic_tag="pt", prerequisite_concepts=[], trap_name="quên trị tuyệt đối",
            student_symptom_patterns=[], root_cause="r", intuitive_remediation="i", sympy_verified=True,
        ),
    )  # fmt: skip


def make_context(tmp_path: Path, **settings) -> PipelineContext:
    config = DistillationSettings(_env_file=None, workspace_dir=tmp_path, **settings)
    db = StateDB(tmp_path / "c.db")
    job, _ = db.get_or_create_job(
        video_sha256="a" * 64, video_path=tmp_path / "v.mp4", source_teacher_id="src_01", subject="Toán"
    )
    return PipelineContext(
        settings=config, state_db=db, video_path=tmp_path / "v.mp4", source_teacher_id="src_01", subject="Toán", job=job
    )


def run_stage(tmp_path: Path, *, sandbox=None, forbidden_terms=("Tên Bịa",), **assets):
    context = make_context(tmp_path, forbidden_terms=list(forbidden_terms))
    job_id = context.require_job().job_id
    context.artifacts["s4_extract_pedagogy"] = ExtractionStageOutput(
        job_id=job_id, source_teacher_id="src_01", subject="Toán", **assets
    )
    result = VerifySanitizeStage(sandbox).execute(context)
    return result.artifact, json.loads(result.extra_artifacts[0].read_text(encoding="utf-8"))


def test_correct_lecture_passes(tmp_path) -> None:
    output, quarantine = run_stage(
        tmp_path,
        claims=[claim("c", 1, RIGHT)],
        misconceptions=[misconception("sqrt((-3)**2) != -3", ["c"])],
        problems=[problem(sources=["c"])],
    )
    assert [c.claim_id for c in output.claims] == ["c"]
    assert output.misconceptions[0].sympy_verified and output.problems[0].verified
    assert output.rejected_count == 0 and quarantine["rejected"] == []
    assert any("min_distinct_teacher_sources" in w for w in output.warnings)


def test_uncorrected_error_is_quarantined_with_dependents(tmp_path) -> None:
    output, quarantine = run_stage(
        tmp_path,
        claims=[claim("c", 1, WRONG)],
        misconceptions=[misconception("sqrt((-3)**2) == 3", ["c"])],
        problems=[problem(sources=["c"]), problem("ghost", sources=["nope"])],
    )
    assert not (output.claims or output.misconceptions or output.problems)
    assert output.rejected_count == 4
    assert '"verified": true' not in json.dumps(quarantine) and '"sympy_verified": true' not in json.dumps(quarantine)


@pytest.mark.parametrize(
    ("spoken_at", "text", "fixed_at", "check", "group", "accepted"),
    [
        (22, "à nhầm dấu", 25, RIGHT, "g", True),
        (40, "sửa lại chỗ này", 40, RIGHT, "g", True),
        (41, "à nhầm dấu", 25, RIGHT, "g", False),
        (22, "à nhầm dấu", 41, RIGHT, "g", False),
        (9, "à nhầm dấu", 25, RIGHT, "g", False),
        (22, "à nhầm dấu", 25, WRONG, "g", False),
        (22, "à nhầm dấu", 25, RIGHT, "other", False),
        (22, "các em hay nhầm dấu", 25, RIGHT, "g", False),
        (22, "không nhầm đâu", 25, RIGHT, "g", False),
    ],
)
def test_lookahead(tmp_path, spoken_at, text, fixed_at, check, group, accepted) -> None:
    output, quarantine = run_stage(
        tmp_path,
        chunks=[speech(spoken_at, text)],
        claims=[claim("bad", 10, WRONG), claim("fix", fixed_at, check, group)],
        problems=[problem(sources=["bad"])],
    )
    assert "bad" not in [c.claim_id for c in output.claims]
    assert bool(output.problems) is accepted
    assert "bad" in [r["item_id"] for r in quarantine["rejected"]]


@pytest.mark.parametrize(
    "text",
    ["À, nhầm dấu rồi", "à thầy viết nhầm", "ờ nhầm", "thầy tính sai rồi các em ạ", "Sửa lại chỗ này nhé", "à nhầm, không phải cộng"],
)  # fmt: skip
def test_admissions_count(text: str) -> None:
    assert is_correction(text)


@pytest.mark.parametrize(
    "text",
    [
        "các em hay nhầm dấu", "không nhầm đâu", "à, không nhầm đâu", "thầy không nhầm đâu", "thầy có nhầm không?",
        "thầy nhầm à?", "đừng nhầm dấu", "nhầm dấu là mất điểm", "nhiều bạn nhầm dấu", "nếu thầy nhầm thì nhắc",
        "à các em hay nhầm dấu", "em nào sai thì sửa lại", "không cần sửa lại", "bước này dễ nhầm",
    ],
)  # fmt: skip
def test_warnings_do_not_count(text: str) -> None:
    assert not is_correction(text)


@pytest.mark.parametrize(
    "check",
    [
        "", "  ", "True", "1 == 1", "x - x", "x - x == 0", "x == x", "x + 1 == 1 + x", "2 > 1", "x*1 == x", "0*x == 0",
        "True == True", "simplify(x + 0) == x", "FiniteSet(1, 2) == FiniteSet(2, 1)",
        "x = 2", "x - 5", "Eq(x, 5)", "x == 5", "x != 2", "(x-2)*(x-3) != x**2 - 5*x + 6", "Eq(x, 2) == Eq(x, 2)",
        "Eq(m, 3) == Eq(m, 5)", "True or 2*3 == 7", "Or(2*3 == 6, 2*3 == 7)", "2*3 == 6 and 2*3 == 7", "2*3 == 6 and 1 == 1",
        "1/0 == 2/0", "__import__('os')", "2 +", "x^2 = 4", "sqrt(x**2) == x", "10**(10**10) == 1", WRONG,
    ],
)  # fmt: skip
def test_gate_rejects(check: str) -> None:
    assert MathGate(get_default_sandbox()).check(check)


@pytest.mark.parametrize(
    "check",
    [
        RIGHT, "(x-2)*(x-3) == x^2 - 5*x + 6", "Eq((x-2)*(x-3), x**2 - 5*x + 6)", "0.1 + 0.2 == 0.3", "0.912*2 == 1.824",
        "1/3 + 1/6 == 0.5", "sqrt((-3)**2) != -3", "2*3 == 6 and 2*3 < 7", "3*10**8/(6*10**14) == 5*10**-7",
        "simplify((3 - x) + (x - 3)) == 0", "solveset(x - 2 >= 0, x, S.Reals) == Interval(2, oo)",
        "solveset(Eq(x/(x - 2) - 2/(x + 2), 8/(x**2 - 4)), x, S.Reals) == EmptySet",
    ],
)  # fmt: skip
def test_gate_accepts(check: str) -> None:
    assert MathGate(get_default_sandbox()).check(check) == ""


@pytest.mark.parametrize(
    ("check", "options", "accepted"),
    [
        (RIGHT, [r"$S = \{2; 3\}$", "S = {2}", "x = 3", "rỗng"], True),
        (RIGHT, ["x = 2", "x = 2; x = 3", "x = 3", "Vô nghiệm"], False),
        (RIGHT, ["cả hai đều đúng", "x = 2", "x = 3", "Vô nghiệm"], False),
        (RIGHT, ["x = 2; x = 3", "x = 3, x = 2", "x = 3", "Vô nghiệm"], False),
        ("0.5*9.8*2**2 == 19.6", ["19,6 m", "9,8 m", "4,9 m", "39,2 m"], True),
        ("2*pi*sqrt(1/4) == pi", [r"$\pi \text{ s}$", r"2\pi s", "1 s", "2 s"], True),
        ("solveset(x - 2 > 0, x, S.Reals) == Interval.open(2, oo)", ["x > 2", r"x \ge 2", "x < 2", "x = 2"], True),
        ("solveset(x - 2 >= 0, x, S.Reals) == Interval(2, oo)", [r"[2; +\infty)", r"(2; +\infty)", "x < 2", "x = 2"], True),
        ("solveset(x - 2 >= 0, x, S.Reals) == Interval(2, oo)", [r"(2; +\infty)", "x < 2", "x = 2", "x = 3"], False),
        ("solveset(x**2 - 4, x, S.Reals) == FiniteSet(-2, 2)", [r"x = \pm 2", "x = 2", "x = -2", "x = 4"], True),
        ("2*3 < 7", ["6", "7", "8", "9"], False),
    ],
)
def test_correct_option_must_match_solution(tmp_path, check, options, accepted) -> None:
    output, _ = run_stage(tmp_path, problems=[problem(checks=[check], options=options)])
    assert bool(output.problems) is accepted


def test_any_bad_step_rejects_problem(tmp_path) -> None:
    output, _ = run_stage(tmp_path, problems=[problem(checks=["2*3 == 7", RIGHT])])
    assert output.problems == []


class BrokenSandbox:
    """Answers like the real sandbox does after a timeout, or raises."""

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error

    def verify_sympy_check(self, *_args, **_kwargs):
        if self.error:
            raise self.error
        return SimpleNamespace(verified=True, result_str="True", simplified_diff="0", error="SANDBOX_TIMEOUT: killed")

    verify_math_equivalence = verify_sympy_check


@pytest.mark.parametrize("error", [None, RuntimeError("worker died")])
def test_sandbox_timeout_or_crash_is_a_failure(tmp_path, error) -> None:
    output, _ = run_stage(
        tmp_path,
        sandbox=BrokenSandbox(error),
        claims=[claim("c", 1, RIGHT), claim("d", 2, "2*3 < 7")],
        misconceptions=[misconception(RIGHT)],
        problems=[problem()],
    )
    assert not (output.claims or output.misconceptions or output.problems)
    assert output.rejected_count == 4


def test_rerun_does_not_duplicate_and_hash_tracks_settings(tmp_path) -> None:
    first = run_stage(tmp_path, claims=[claim("c", 1, WRONG)])
    assert run_stage(tmp_path, claims=[claim("c", 1, WRONG)]) == first
    stage = VerifySanitizeStage()
    hashes = {
        stage.compute_input_hash(make_context(tmp_path, **settings))
        for settings in ({}, {"forbidden_terms": ["Tên Bịa"]}, {"min_distinct_teacher_sources": 1})
    }
    assert len(hashes) == 3
