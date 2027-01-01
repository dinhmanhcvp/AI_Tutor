"""Tests for distill-p10-theory-review: Stage 5 pending queue, CLI review-pending, and Stage 6 reviewed_theory.json."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from unittest import mock

from typer.testing import CliRunner

from distillation import cli, pipeline
from distillation.backend_bridge import PreVerifiedProblem, VerifiedStep, get_default_sandbox
from distillation.config import DistillationSettings
from distillation.schemas.aligned import AlignedChunk
from distillation.schemas.distilled import MisconceptionNode, StyleCard
from distillation.schemas.extraction import (
    ExtractionStageOutput,
    IsomorphicProblemCandidate,
    MathStepClaim,
    MisconceptionCandidate,
    VerifiedAssets,
)
from distillation.schemas.raw import ASRStageOutput, ProsodyStats, TranscriptSegment
from distillation.schemas.review import (
    PendingTheoryQueue,
    ReviewDecisionRecord,
    load_pending_queue,
    load_review_decisions,
    misconception_content_hash,
    problem_content_hash,
    save_review_decisions,
)
from distillation.stages import s5_verify_sanitize as s5
from distillation.stages import s6_index_export as s6
from distillation.stages.base import PipelineContext, hash_stage_inputs
from distillation.state_db import StateDB, atomic_write_json, atomic_write_text
from distillation.tests.test_sympy_verification_gate import BrokenSandbox, RIGHT, WRONG

FORBIDDEN_NAME = "Nguyễn Văn Tèo"


def make_claim(claim_id: str, check: str, *, at: float = 5.0, group: str = "g1", latex: str = "F = ma") -> MathStepClaim:
    return MathStepClaim(
        claim_id=claim_id,
        chunk_id="ch1",
        timestamp_sec=at,
        group_key=group,
        latex=latex,
        sympy_check=check,
    )


def make_speech(at: float, text: str) -> AlignedChunk:
    return AlignedChunk(
        chunk_id="ch1",
        job_id="j",
        keyframe_id="k1",
        window_start_sec=0.0,
        window_end_sec=90.0,
        keyframe_timestamp_sec=0.0,
        transcript_segments=[TranscriptSegment(start_sec=at, end_sec=at + 2.0, text=text)],
    )


def make_theory_misc(
    node_id: str = "misc_1",
    *,
    check: str = "",
    sources: list[str] | tuple[str, ...] = (),
    trap_name: str = "Nhầm quán tính là lực",
    symptom: str = "vật chuyển động được là nhờ lực quán tính",
    root_cause: str = "Chưa phân biệt tính chất giữ vận tốc với lực tác dụng",
    remediation: str = "Quán tính là tính chất bảo toàn vận tốc, không phải lực.",
    counterexample: str | None = None,
    subject: str = "physics_10",
) -> MisconceptionCandidate:
    return MisconceptionCandidate(
        counterexample_check=check,
        source_claim_ids=list(sources),
        node=MisconceptionNode(
            node_id=node_id,
            subject=subject,
            topic_tag="newton_1",
            prerequisite_concepts=["lực", "vận tốc"],
            trap_name=trap_name,
            student_symptom_patterns=[symptom],
            root_cause=root_cause,
            intuitive_remediation=remediation,
            verified_counterexample_latex=counterexample,
            sympy_verified=True,  # Must be forced to False in pending queue!
        ),
    )


def make_theory_problem(
    problem_id: str = "prob_1",
    *,
    checks: tuple[str, ...] = ("theory",),
    sources: list[str] | tuple[str, ...] = (),
    statement: str = "Khi hợp lực tác dụng lên vật bằng không, vật đang chuyển động sẽ thế nào?",
    options: dict[str, str] | None = None,
    correct_option: str = "A",
    trap_explanation: str = "Học sinh hay nghĩ không có lực thì vật phải dừng lại.",
    subject: str = "physics_10",
) -> IsomorphicProblemCandidate:
    opts = options or {
        "A": "Tiếp tục chuyển động thẳng đều",
        "B": "Dừng lại ngay lập tức",
        "C": "Chuyển động chậm dần đều",
        "D": "Chuyển động nhanh dần đều",
    }
    return IsomorphicProblemCandidate(
        source_claim_ids=list(sources),
        problem=PreVerifiedProblem(
            problem_id=problem_id,
            subject=subject,
            topic_tag="newton_1",
            difficulty="easy",
            verified=True,  # Must be forced to False in pending queue!
            statement_latex=statement,
            options=opts,
            correct_option=correct_option,
            trap_option="C",
            trap_explanation=trap_explanation,
            verified_steps=[
                VerifiedStep(
                    step_id=f"{problem_id}_s{i}",
                    latex=r"\text{Định luật I Newton}",
                    sympy_check=chk,
                    key_point="Hợp lực bằng 0 thì gia tốc bằng 0.",
                )
                for i, chk in enumerate(checks, start=1)
            ],
        ),
    )


def run_s5(
    tmp_path: Path,
    *,
    job_sha: str = "a" * 64,
    teacher_id: str = "src_01",
    subject: str = "physics_10",
    forbidden_terms: tuple[str, ...] = (FORBIDDEN_NAME, "Tèo"),
    sandbox=None,
    **assets,
) -> tuple[VerifiedAssets, dict, PendingTheoryQueue, PipelineContext]:
    settings = DistillationSettings(
        _env_file=None,
        workspace_dir=tmp_path / "workspace",
        forbidden_terms=list(forbidden_terms),
    )
    settings.ensure_workspace_dirs()
    db = StateDB(settings.resolved_checkpoints_db_path)
    video_path = tmp_path / f"{teacher_id}.mp4"
    job, _ = db.get_or_create_job(
        video_sha256=job_sha,
        video_path=video_path,
        source_teacher_id=teacher_id,
        subject=subject,
    )
    context = PipelineContext(
        settings=settings,
        state_db=db,
        video_path=video_path,
        source_teacher_id=teacher_id,
        subject=subject,
        job=job,
    )
    context.artifacts["s4_extract_pedagogy"] = ExtractionStageOutput(
        job_id=job.job_id,
        source_teacher_id=teacher_id,
        subject=subject,
        **assets,
    )
    result = s5.VerifySanitizeStage(sandbox).execute(context)
    quarantine = json.loads(result.extra_artifacts[0].read_text(encoding="utf-8"))
    pending = load_pending_queue(result.extra_artifacts[1])
    return result.artifact, quarantine, pending, context


def seed_finished_job_for_cli(
    workspace: Path,
    *,
    sha: str = "1" * 64,
    teacher_id: str = "src_01",
    subject: str = "physics_10",
    forbidden_terms: list[str] | None = None,
    **s4_assets,
) -> str:
    terms = [FORBIDDEN_NAME] if forbidden_terms is None else forbidden_terms
    settings = DistillationSettings(_env_file=None, workspace_dir=workspace, forbidden_terms=terms)
    settings.ensure_workspace_dirs()
    db = StateDB(settings.resolved_checkpoints_db_path)
    video = workspace / f"{sha[:8]}.mp4"
    video.write_bytes(b"synthetic")
    stage_names = (
        "s0_ingest",
        "s1_asr_prosody",
        "s2_keyframe_ocr",
        "s3_align_prune",
        "s4_extract_pedagogy",
        "s5_verify_sanitize",
        "s6_index_export",
    )
    job, _ = db.get_or_create_job(
        video_sha256=sha,
        video_path=video,
        source_teacher_id=teacher_id,
        subject=subject,
        stage_names=stage_names,
    )
    asr = ASRStageOutput(
        job_id=job.job_id,
        audio_wav_path=str(video),
        prosody=ProsodyStats(speaking_rate_wpm=130.0, post_question_pause_sec=1.0, turn_word_count=15.0),
    )
    s4_out = ExtractionStageOutput(
        job_id=job.job_id,
        source_teacher_id=teacher_id,
        subject=subject,
        **s4_assets,
    )
    job_art_dir = settings.artifacts_dir / job.job_id
    for stage_name in ("s0_ingest", "s2_keyframe_ocr", "s3_align_prune", "s6_index_export"):
        db.save_stage_done(job.job_id, stage_name, job_art_dir / f"{stage_name}.json", {"ok": True})
    db.save_stage_done(job.job_id, "s1_asr_prosody", job_art_dir / "s1_asr_prosody.json", asr)
    db.save_stage_done(job.job_id, "s4_extract_pedagogy", job_art_dir / "s4_extract_pedagogy.json", s4_out)

    ctx = PipelineContext(
        settings=settings,
        state_db=db,
        video_path=video,
        source_teacher_id=teacher_id,
        subject=subject,
        job=job,
    )
    ctx.artifacts["s4_extract_pedagogy"] = s4_out
    s5_res = s5.VerifySanitizeStage().execute(ctx)
    db.save_stage_done(
        job.job_id,
        "s5_verify_sanitize",
        s5_res.artifact_path,
        s5_res.artifact,
        extra_artifacts=s5_res.extra_artifacts,
    )
    atomic_write_text(job_art_dir / pipeline.TERMS_FILE, pipeline.terms_fingerprint(settings))
    atomic_write_text(job_art_dir / pipeline.MOCK_FILE, "[]")
    db.mark_job_done(job.job_id)
    return job.job_id


# --- 1. Stage 5 classification & pending queue rules ---


@pytest.mark.parametrize(
    "unverifiable_check",
    [
        "",
        "   ",
        "theory",
        "True",
        "None",
        "x - 5",
        "F / m",
        "1 == 1",
        "x == x",
        "2 > 1",
        "True == True",
        "2*3 == 6 and 1 == 1",
    ],
)
def test_unverifiable_checks_and_empty_claims_enter_pending_queue(tmp_path: Path, unverifiable_check: str) -> None:
    step_check = unverifiable_check if unverifiable_check else "   "
    output, quarantine, pending, ctx = run_s5(
        tmp_path,
        claims=[make_claim("c_theory", unverifiable_check)],
        misconceptions=[make_theory_misc("m1", check=unverifiable_check, sources=["c_theory"])],
        problems=[make_theory_problem("p1", checks=(step_check,), sources=["c_theory"])],
    )
    # Never placed in verified lists
    assert output.misconceptions == []
    assert output.problems == []
    assert output.claims == []
    assert output.pending_count == 2
    # Claim itself stays audited in quarantine, while the misconception and problem go to pending
    assert [r["item_type"] for r in quarantine["rejected"]] == ["claim"]
    assert len(pending.misconceptions) == 1 and pending.misconceptions[0].sympy_verified is False
    assert len(pending.problems) == 1 and pending.problems[0].verified is False
    pending_raw = (ctx.settings.review_dir / f"{output.job_id}_pending.json").read_text(encoding="utf-8")
    assert '"sympy_verified": true' not in pending_raw and '"verified": true' not in pending_raw


@pytest.mark.parametrize(
    "false_or_unsafe_check",
    [
        "2 == 3",
        "1 == 1 and 2 == 3",
        "0*x == 1",
        "x - x == 5",
        "2 < 1",
        "True == False",
        "False",
        "True or 2 == 3",
        "Or(2 == 2, 2 == 3)",
        "sqrt(x**2) == x",
        WRONG,
        "1/0 == 1/0",
        "1 / 0",
        "__import__('os')",
        "10**(10**10)",
        "10**(10**10) == 10**(10**10)",
        "2 +",
        "x = 2",
        "x + " * 300 + "1",
    ],
)
def test_false_or_unsafe_checks_never_enter_pending_queue(tmp_path: Path, false_or_unsafe_check: str) -> None:
    output, quarantine, pending, _ = run_s5(
        tmp_path,
        claims=[make_claim("c_bad", false_or_unsafe_check)],
        misconceptions=[
            make_theory_misc("m_direct", check=false_or_unsafe_check),
            make_theory_misc("m_dep", check="", sources=["c_bad"]),
        ],
        problems=[
            make_theory_problem("p_direct", checks=("theory", false_or_unsafe_check)),
            make_theory_problem("p_dep", checks=("theory",), sources=["c_bad"]),
        ],
    )
    assert output.misconceptions == [] and output.problems == []
    assert pending.misconceptions == [] and pending.problems == []
    assert output.pending_count == 0
    assert output.rejected_count == 5
    assert len(quarantine["rejected"]) == 5


def test_wrong_answer_option_and_sandbox_failure_never_enter_pending_queue(tmp_path: Path) -> None:
    # Step 1 is unverifiable ("theory"), Step 2 is verified (3*4 == 12), but option A says 99 N (wrong answer!)
    wrong_opt_problem = make_theory_problem(
        "p_wrong_opt",
        checks=("theory", "3*4 == 12"),
        options={"A": "99 N", "B": "12 N", "C": "7 N", "D": "1 N"},
        correct_option="A",
    )
    output, _, pending, _ = run_s5(tmp_path / "wrong_opt", problems=[wrong_opt_problem])
    assert output.problems == [] and pending.problems == [] and output.rejected_count == 1

    # Broken / timed-out sandbox on trivial/non-comparison checks must quarantine, never queue
    output2, _, pending2, _ = run_s5(
        tmp_path / "broken_sb",
        sandbox=BrokenSandbox(None),
        misconceptions=[make_theory_misc("m_sb", check="1 == 1")],
        problems=[make_theory_problem("p_sb", checks=("theory",))],
    )
    assert pending2.misconceptions == [] and pending2.problems == [] and output2.rejected_count == 2


def test_teacher_self_corrected_claim_excludes_dependent_theory_from_pending_queue(tmp_path: Path) -> None:
    # Both math-error self-correction and theory self-correction must quarantine dependent theory items
    output, _, pending, _ = run_s5(
        tmp_path,
        chunks=[make_speech(20.0, "à thầy nói nhầm chỗ này, sửa lại nhé")],
        claims=[
            make_claim("c_old_math", WRONG, at=10.0, group="g_math"),
            make_claim("c_fix_math", RIGHT, at=25.0, group="g_math"),
            make_claim("c_old_theory", "", at=12.0, group="g_theory"),
            make_claim("c_fix_theory", "", at=26.0, group="g_theory", latex="F = m a"),
        ],
        misconceptions=[
            make_theory_misc("m_from_old_math", check="", sources=["c_old_math"]),
            make_theory_misc("m_from_old_theory", check="", sources=["c_old_theory"], trap_name="Lỗi từ câu nói nhịu"),
            make_theory_misc("m_from_fixed_theory", check="", sources=["c_fix_theory"], trap_name="Lỗi từ câu đã sửa"),
        ],
    )
    assert output.misconceptions == []
    assert [m.node_id for m in pending.misconceptions] == ["m_from_fixed_theory"]


def test_forbidden_terms_and_ads_in_theory_items_are_quarantined_or_scrubbed(tmp_path: Path) -> None:
    output, quarantine, pending, ctx = run_s5(
        tmp_path,
        forbidden_terms=(FORBIDDEN_NAME, "Tèo", "Học Viện Sao Chổi"),
        misconceptions=[
            # Forbidden name inside formula -> cannot scrub safely -> MUST be quarantined!
            make_theory_misc("m_formula_name", counterexample=r"v_{Tèo} = 0", trap_name="Lỗi công thức riêng"),
            # Ad / phone in theory item -> MUST be quarantined!
            make_theory_misc("m_ad", remediation="Đăng ký khóa luyện đề 500k hoặc gọi 0912345678", trap_name="Lỗi quảng cáo"),
            # Clean theory item with teacher name in prose -> scrubbed to neutral, zero name leak
            make_theory_misc("m_prose", remediation=f"Nhớ lời thầy {FORBIDDEN_NAME} dặn về quán tính."),
        ],
        problems=[
            make_theory_problem("p_formula_name", statement=r"Tính v_{Tèo} khi hợp lực bằng 0"),
        ],
    )
    assert [m.node_id for m in pending.misconceptions] == ["m_prose"]
    assert pending.problems == []
    assert "Tèo" not in pending.misconceptions[0].intuitive_remediation
    assert "giáo viên" in pending.misconceptions[0].intuitive_remediation
    assert output.rejected_count == 3

    pending_bytes = (ctx.settings.review_dir / f"{output.job_id}_pending.json").read_text(encoding="utf-8").casefold()
    quarantine_text = json.dumps(quarantine, ensure_ascii=False).casefold()
    for secret in ("tèo", "teo", "sao chổi", "0912345678", "500k"):
        assert secret not in pending_bytes
        assert secret not in quarantine_text


def test_rerun_replaces_pending_file_with_empty_queue_and_old_s5_cache_is_invalidated(tmp_path: Path) -> None:
    # First run writes 1 pending item
    out1, _, pending1, ctx = run_s5(tmp_path, misconceptions=[make_theory_misc("m1")])
    pending_path = ctx.settings.review_dir / f"{out1.job_id}_pending.json"
    assert pending1.total_count == 1 and pending_path.is_file()

    # Second run on same job with 0 pending items replaces file with an empty queue
    _, _, pending2, _ = run_s5(tmp_path, misconceptions=[])
    assert pending2.total_count == 0
    reloaded = load_pending_queue(pending_path)
    assert reloaded.misconceptions == [] and reloaded.problems == []

    # Old Stage 5 checkpoint with GATE_VERSION = 1 hash is rejected by StateDB.can_skip_stage
    stage = s5.VerifySanitizeStage()
    old_v1_hash = hash_stage_inputs(
        {
            "stage": stage.stage_name,
            "gate_version": 1,
            "video_sha256": ctx.require_job().video_sha256,
            "forbidden_terms": sorted(ctx.settings.forbidden_terms),
            "min_distinct_teacher_sources": ctx.settings.min_distinct_teacher_sources,
        }
    )
    new_v2_hash = stage.compute_input_hash(ctx)
    assert old_v1_hash != new_v2_hash
    s5_art_path = ctx.stage_artifact_path(stage.stage_name)
    ctx.state_db.save_stage_done(
        out1.job_id,
        stage.stage_name,
        s5_art_path,
        out1,
        extra_artifacts=[ctx.settings.quarantine_dir / f"{out1.job_id}_rejected.json"],
        input_hash=old_v1_hash,
    )
    assert ctx.state_db.can_skip_stage(out1.job_id, stage.stage_name, expected_input_hash=new_v2_hash) is False


# --- 2. CLI review-pending, status, content-hash invalidation, and export-to-tutor ---


def invoke_cli(workspace: Path, *args: str, user_input: str | None = None, min_sources: int = 1, terms: list[str] | None = None):
    env = {
        "WORKSPACE_DIR": str(workspace),
        "MIN_DISTINCT_TEACHER_SOURCES": str(min_sources),
        "FORBIDDEN_TERMS": json.dumps([FORBIDDEN_NAME] if terms is None else terms),
    }
    runner = CliRunner()
    if user_input is None:
        return runner.invoke(cli.app, [str(a) for a in args], env=env)
    with mock.patch.object(cli, "_is_interactive_stdin", return_value=True):
        return runner.invoke(cli.app, [str(a) for a in args], input=user_input, env=env)


def test_cli_review_pending_saves_per_item_dedupes_across_jobs_and_updates_status(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    job1 = seed_finished_job_for_cli(
        workspace,
        sha="1" * 64,
        teacher_id="src_01",
        misconceptions=[
            make_theory_misc("misc_job1_a", trap_name="Lỗi lý thuyết A"),
            make_theory_misc("misc_job1_b", trap_name="Lỗi lý thuyết B", root_cause="Nguyên nhân B"),
        ],
        problems=[make_theory_problem("prob_job1")],
    )
    # Second job has identical content for Lỗi lý thuyết A & prob, despite different job-scoped IDs!
    job2 = seed_finished_job_for_cli(
        workspace,
        sha="2" * 64,
        teacher_id="src_02",
        misconceptions=[make_theory_misc("misc_job2_a", trap_name="Lỗi lý thuyết A")],
        problems=[make_theory_problem("prob_job2")],
    )

    st_before = invoke_cli(workspace, "status")
    assert st_before.exit_code == 0
    assert "chờ duyệt 3" in st_before.output and "chờ duyệt 2" in st_before.output

    # Approve item 1 ("d"), quit on item 2 ("t"): item 1 must already be persisted to decisions.json!
    partial = invoke_cli(workspace, "review-pending", "--job-id", job1, user_input="d\nt\n")
    assert partial.exit_code == 0, partial.output
    assert "Tên lỗi sai: Lỗi lý thuyết A" in partial.output
    assert "Biểu hiện:" in partial.output and "Nguyên nhân:" in partial.output and "Cách gỡ:" in partial.output
    decisions_path = workspace / "review" / "decisions.json"
    saved = load_review_decisions(decisions_path)
    assert len(saved) == 1 and next(iter(saved.values())).decision == "approved"

    # Resume job1: item 1 is NOT asked again; reject item 2 ("b"), defer item 3 ("s")
    resumed = invoke_cli(workspace, "review-pending", "--job-id", job1, user_input="b\ns\n")
    assert resumed.exit_code == 0, resumed.output
    assert "Lỗi lý thuyết A" not in resumed.output
    assert "Lỗi lý thuyết B" in resumed.output
    assert "Đề bài:" in resumed.output and "Phương án:" in resumed.output and "Giải thích bẫy:" in resumed.output
    assert len(load_review_decisions(decisions_path)) == 2

    # Now approve the remaining problem via job2: Lỗi lý thuyết A was ALREADY approved in job1, so job2 only asks 1 item!
    review_j2 = invoke_cli(workspace, "review-pending", "--job-id", job2, user_input="d\n")
    assert review_j2.exit_code == 0, review_j2.output
    assert "Lỗi lý thuyết A" not in review_j2.output
    assert "Đề bài:" in review_j2.output

    # Re-running review-pending on either job now says nothing left to review, and status shows chờ duyệt 0
    again = invoke_cli(workspace, "review-pending", "--job-id", job1)
    assert again.exit_code == 0 and "Không có mục nào chờ duyệt" in again.output
    st_after = invoke_cli(workspace, "status")
    assert st_after.output.count("chờ duyệt 0") == 2


def test_unapproved_is_not_exported_and_editing_one_char_invalidates_approval(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    out_dir = tmp_path / "distilled"
    job_id = seed_finished_job_for_cli(
        workspace,
        misconceptions=[
            make_theory_misc("m_approve", trap_name="Nhầm vận tốc với gia tốc"),
            make_theory_misc("m_reject", trap_name="Lỗi sẽ bị bỏ", root_cause="Nguyên nhân bỏ"),
        ],
        problems=[make_theory_problem("p_wait")],
        style_cards=[
            StyleCard(
                card_id="sc1",
                fsm_state="TRAP_WARNING",
                subject="physics_10",
                topic_tag="newton_1",
                trigger_situation="Học sinh nhầm quán tính",
                pedagogical_move="Đặt câu hỏi phản biện",
                rewritten_templates=["Nếu không có ma sát thì vật có dừng lại không?"],
                max_words_recommended=20,
                tone_tags=["calm"],
            )
        ],
    )

    # 1) Before any approval: reviewed_theory.json must NOT be written, counts of unexported theory items reported
    exp_unapproved = invoke_cli(workspace, "export-to-tutor", "--out", str(out_dir))
    assert exp_unapproved.exit_code == 0, exp_unapproved.output
    assert not (out_dir / "reviewed_theory.json").exists()
    assert "3 chưa quyết" in exp_unapproved.output
    assert json.loads((out_dir / "misconception_graph.json").read_text(encoding="utf-8"))["items"] == []
    assert not (out_dir / "isomorphic_problems.json").exists()

    # 2) Approve m_approve ("d"), reject m_reject ("b"), defer p_wait ("s"), then export
    rev = invoke_cli(workspace, "review-pending", "--job-id", job_id, user_input="d\nb\ns\n")
    assert rev.exit_code == 0, rev.output

    exp_approved = invoke_cli(workspace, "export-to-tutor", "--out", str(out_dir))
    assert exp_approved.exit_code == 0, exp_approved.output
    assert "1 chưa quyết, 1 đã bỏ" in exp_approved.output
    reviewed = json.loads((out_dir / "reviewed_theory.json").read_text(encoding="utf-8"))
    assert set(reviewed.keys()) == {"version", "misconceptions", "problems"}
    assert len(reviewed["misconceptions"]) == 1 and reviewed["problems"] == []
    item = reviewed["misconceptions"][0]
    assert item["trap_name"] == "Nhầm vận tốc với gia tốc"
    assert item["sympy_verified"] is False and item["human_approved"] is True
    # Still NOT mixed into misconception_graph.json or isomorphic_problems.json!
    assert json.loads((out_dir / "misconception_graph.json").read_text(encoding="utf-8"))["items"] == []
    assert not (out_dir / "isomorphic_problems.json").exists()

    # 3) Edit ONE character in the approved item -> approval no longer matches; must re-review and must NOT export!
    pending_path = workspace / "review" / f"{job_id}_pending.json"
    edited_text = pending_path.read_text(encoding="utf-8").replace(
        "Nhầm vận tốc với gia tốc", "Nhầm vận tốc với gia tốC"
    )
    pending_path.write_text(edited_text, encoding="utf-8")

    st = invoke_cli(workspace, "status")
    assert "chờ duyệt 2" in st.output  # the edited item + p_wait are both undecided now

    exp_after_edit = invoke_cli(workspace, "export-to-tutor", "--out", str(out_dir))
    assert exp_after_edit.exit_code == 0, exp_after_edit.output
    assert not (out_dir / "reviewed_theory.json").exists()  # old reviewed_theory.json atomically removed!
    assert "2 chưa quyết, 1 đã bỏ" in exp_after_edit.output


def test_corrupt_decisions_file_errors_without_overwriting(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    job_id = seed_finished_job_for_cli(workspace, misconceptions=[make_theory_misc("m1")])
    decisions_path = workspace / "review" / "decisions.json"
    broken_payload = b"{ broken json: do not overwrite me!"
    decisions_path.write_bytes(broken_payload)

    res_review = invoke_cli(workspace, "review-pending", "--job-id", job_id, user_input="d\n")
    assert res_review.exit_code == 1
    assert "hỏng" in res_review.output
    assert decisions_path.read_bytes() == broken_payload

    res_export = invoke_cli(workspace, "export-to-tutor", "--out", str(tmp_path / "out"))
    assert res_export.exit_code == 1
    assert "hỏng" in res_export.output
    assert decisions_path.read_bytes() == broken_payload


def test_non_interactive_stdin_exits_without_auto_approving(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    workspace = tmp_path / "ws"
    job_id = seed_finished_job_for_cli(workspace, misconceptions=[make_theory_misc("m1")])
    decisions_path = workspace / "review" / "decisions.json"

    # Case 1: CliRunner with no input
    res_no_input = invoke_cli(workspace, "review-pending", "--job-id", job_id)
    assert res_no_input.exit_code == 1
    assert not decisions_path.exists()

    # Case 2: Non-TTY StringIO even if "d\n" is piped in
    monkeypatch.setenv("WORKSPACE_DIR", str(workspace))
    monkeypatch.setenv("FORBIDDEN_TERMS", json.dumps([FORBIDDEN_NAME]))
    monkeypatch.setattr(sys, "stdin", io.StringIO("d\n"))
    with pytest.raises(cli.typer.Exit) as exc_info:
        cli.review_pending(job_id=job_id)
    assert exc_info.value.exit_code == 1
    assert not decisions_path.exists()

    # Case 3: Real subprocess with piped "d\n" (stdin.isatty() is False)
    child_env = {
        **os.environ,
        "WORKSPACE_DIR": str(workspace),
        "FORBIDDEN_TERMS": json.dumps([FORBIDDEN_NAME]),
    }
    proc = subprocess.run(
        [sys.executable, "-m", "distillation.cli", "review-pending", "--job-id", job_id],
        input=b"d\n",
        env=child_env,
        capture_output=True,
        timeout=30,
    )
    assert proc.returncode == 1
    assert not decisions_path.exists()


def test_stage6_export_guards_forbidden_terms_teacher_id_and_atomic_swap_for_reviewed_theory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "out"
    base_job = s6.JobExport(
        assets=VerifiedAssets(job_id="j1", source_teacher_id="src_01", subject="physics_10"),
        asr=ASRStageOutput(
            job_id="j1",
            audio_wav_path="a.wav",
            prosody=ProsodyStats(speaking_rate_wpm=120.0, post_question_pause_sec=1.0, turn_word_count=10.0),
        ),
    )

    clean_node = make_theory_misc("m_clean").node.model_copy(update={"sympy_verified": False})
    clean_prob = make_theory_problem("p_clean").problem.model_copy(update={"verified": False})
    decisions = {
        misconception_content_hash(clean_node): ReviewDecisionRecord(
            decision="approved", item_type="misconception", updated_at="2027-01-01T00:00:00+00:00"
        ),
        problem_content_hash(clean_prob): ReviewDecisionRecord(
            decision="approved", item_type="problem", updated_at="2027-01-01T00:00:00+00:00"
        ),
    }
    queue = PendingTheoryQueue(job_id="j1", misconceptions=[clean_node], problems=[clean_prob])

    report = s6.export_assets(
        [base_job], out, pending_queues=[queue], decisions=decisions, forbidden_terms=[FORBIDDEN_NAME]
    )
    assert report.counts["reviewed_theory.json"] == 2
    exported = json.loads((out / "reviewed_theory.json").read_text(encoding="utf-8"))
    assert exported["problems"][0]["verified"] is False and exported["problems"][0]["human_approved"] is True
    assert exported["misconceptions"][0]["sympy_verified"] is False and exported["misconceptions"][0]["human_approved"] is True
    before_bytes = (out / "reviewed_theory.json").read_bytes()

    # Forbidden term or source_teacher_id inside approved theory item is refused and leaves previous export intact
    for bad_text in (f"Mẹo của {FORBIDDEN_NAME}", "Nguồn từ giáo viên src_01"):
        leaked_node = clean_node.model_copy(update={"intuitive_remediation": bad_text})
        leaked_decisions = {
            misconception_content_hash(leaked_node): ReviewDecisionRecord(
                decision="approved", item_type="misconception", updated_at="2027-01-01T00:00:00+00:00"
            )
        }
        leaked_queue = PendingTheoryQueue(job_id="j1", misconceptions=[leaked_node])
        with pytest.raises(s6.ExportError):
            s6.export_assets(
                [base_job], out, pending_queues=[leaked_queue], decisions=leaked_decisions, forbidden_terms=[FORBIDDEN_NAME]
            )
        assert (out / "reviewed_theory.json").read_bytes() == before_bytes


def test_review_pending_problem_shows_sympy_unverified_warning(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    job_id = seed_finished_job_for_cli(workspace, problems=[make_theory_problem("prob_warn")])
    res = invoke_cli(workspace, "review-pending", "--job-id", job_id, user_input="s\n")
    assert res.exit_code == 0, res.output
    assert "Lưu ý: SymPy chưa kiểm đáp án này, hãy tự kiểm trước khi duyệt." in res.output
