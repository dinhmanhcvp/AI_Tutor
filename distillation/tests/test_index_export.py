"""Stage 6 tests: merge, gates, determinism and atomic replacement."""

from __future__ import annotations

import json
import shutil
from types import SimpleNamespace

import pytest

from distillation.stages import s6_index_export as s6
from distillation.schemas.distilled import MathPronunciationEntry, MisconceptionNode, PacingTelemetry, StyleCard
from distillation.schemas.extraction import VerifiedAssets
from distillation.schemas.raw import ASRStageOutput, ProsodyStats
from distillation.tests.conftest import make_test_settings


def card(card_id="c1", **kw):
    return StyleCard(**{
        "card_id": card_id, "fsm_state": "TRAP_WARNING", "subject": "math", "topic_tag": "sqrt",
        "trigger_situation": "quên điều kiện", "pedagogical_move": "hỏi ngược lại",
        "rewritten_templates": ["a"], "max_words_recommended": 20, "tone_tags": ["calm"], **kw,
    })


def node(node_id="n1", **kw):
    return MisconceptionNode(**{
        "node_id": node_id, "subject": "math", "topic_tag": "sqrt", "prerequisite_concepts": ["căn"],
        "trap_name": "quên điều kiện căn thức", "student_symptom_patterns": [node_id],
        "root_cause": "không đặt điều kiện trước khi bình phương hai vế", "intuitive_remediation": "thử lại",
        "sympy_verified": True, **kw,
    })


def lex(spoken="x bình phương", frequency=1, pattern="x^2", **kw):
    return MathPronunciationEntry(
        latex_pattern=pattern, spoken_vi=spoken, domain="math", example_context="", frequency=frequency, **kw
    )


def problem(**kw):
    return s6.ProblemBank.model_fields["problems"].annotation.__args__[0](**{
        "problem_id": "p1", "subject": "math", "topic_tag": "sqrt", "difficulty": "easy", "statement_latex": "x",
        "options": dict.fromkeys("ABCD", "1"), "correct_option": "A", "trap_option": "B", "trap_explanation": "e",
        "verified_steps": [{"step_id": "s", "latex": "x", "sympy_check": "True", "key_point": "k"}], **kw,
    })


def job(job_id="j1", teacher="src_01", wpm=(100.0, 200.0), **assets):
    return s6.JobExport(
        assets=VerifiedAssets(job_id=job_id, source_teacher_id=teacher, subject="math", **assets),
        asr=ASRStageOutput(
            job_id=job_id, audio_wav_path="a.wav",
            prosody=ProsodyStats(
                speaking_rate_wpm=0, post_question_pause_sec=0, turn_word_count=0,
                phase_wpm_values=list(wpm), post_question_pauses_sec=[1.0, 2.0],
            ),
        ),
        segments=[{
            "segment_id": "s", "chunk_id": "c", "job_id": job_id, "source_teacher_id": teacher, "subject": "math",
            "fsm_state": "TRAP_WARNING", "start_sec": 0, "end_sec": 60, "raw_spoken_text": "x",
            "resolved_text": "một hai ba",
        }],
    )


def items(out, name):
    return json.loads((out / name).read_text(encoding="utf-8"))["items"]


def snapshot(out):
    return {p.name: p.read_bytes() for p in out.glob("*.json")}


def chroma_rows(out, tmp_path):
    import chromadb

    copy = shutil.copytree(out / "chroma_style_db", tmp_path / f"probe{len(list(tmp_path.iterdir()))}")
    client = chromadb.PersistentClient(path=str(copy))
    try:
        return client.get_collection("style_cards", embedding_function=None).get(
            include=["metadatas", "documents", "embeddings"]
        )
    finally:
        client.close()


def two_jobs():
    return [
        job("j1", style_cards=[card("c1")], misconceptions=[node("n1", observed_frequency=2)],
            pronunciations=[lex(), lex("ích mũ hai", 3), lex("hiếm", pattern="y")], problems=[problem()]),
        job("j2", "src_02", wpm=(300.0, 400.0), style_cards=[card("c2", rewritten_templates=["b"])],
            misconceptions=[node("n2", verified_counterexample_latex="x=1")], pronunciations=[lex()]),
        job("j3", "src_02", style_cards=[card("c3")]),
    ]


def test_merge_outputs_and_rerun_is_identical(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "notes.txt").write_text("mine", encoding="utf-8")
    report = s6.export_assets(two_jobs(), out)

    [merged_card] = items(out, "style_cards.json")
    assert merged_card["source_count"] == 2 and merged_card["rewritten_templates"] == ["a", "b"]
    [merged_node] = items(out, "misconception_graph.json")
    assert merged_node["observed_frequency"] == 3 and merged_node["student_symptom_patterns"] == ["n1", "n2"]
    assert merged_node["verified_counterexample_latex"] == "x=1"
    [reading] = items(out, "math_tts_lexicon.json")
    assert (reading["spoken_vi"], reading["frequency"], reading["approved"]) == ("ích mũ hai", 3, False)
    assert report.conflicts
    s6.ProblemBank.model_validate_json((out / "isomorphic_problems.json").read_text(encoding="utf-8"))
    rows = chroma_rows(out, tmp_path)
    assert rows["ids"] == ["c1"] and rows["metadatas"][0]["embedding_name"] == s6.EMBEDDING_NAME
    assert json.loads(rows["documents"][0]) == merged_card
    expected = s6.embed_text("quên điều kiện hỏi ngược lại")
    assert list(rows["embeddings"][0]) == pytest.approx(expected, abs=1e-6)
    assert not any(b"src_0" in data for data in snapshot(out).values())

    first = snapshot(out)
    s6.export_assets(two_jobs()[::-1] + two_jobs()[:1], out)  # reordered, duplicated job
    assert snapshot(out) == first
    assert chroma_rows(out, tmp_path)["ids"] == ["c1"]
    assert (out / "notes.txt").read_text(encoding="utf-8") == "mine"
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".out")]


def test_distinct_subjects_and_texts_are_not_merged(tmp_path):
    nodes = [node("a"), node("b", subject="physics"), node("c", trap_name="nhầm dấu", root_cause="chuyển vế")]
    s6.export_assets([job(misconceptions=nodes)], tmp_path / "out")
    assert len(items(tmp_path / "out", "misconception_graph.json")) == 3


def test_gates_write_nothing(tmp_path):
    out = tmp_path / "out"
    for bad, kwargs in (
        (job(misconceptions=[node(sympy_verified=False)]), {}),
        (job(problems=[problem(verified=False)]), {}),
        (job(), {"min_sources": 2}),
        (job(style_cards=[card(trigger_situation="thầy src_01 nói")]), {}),
    ):
        with pytest.raises(s6.ExportError):
            s6.export_assets([bad], out, **kwargs)
    assert not list(tmp_path.iterdir())


def test_latex_readings_dropped_and_approved_single_kept(tmp_path):
    entries = [lex(r"\frac{a}{b}", 5), lex("a trên b", approved=True, pattern="a/b")]
    report = s6.export_assets([job(pronunciations=entries)], tmp_path / "out")
    assert [e["spoken_vi"] for e in items(tmp_path / "out", "math_tts_lexicon.json")] == ["a trên b"]
    assert report.warnings


def test_telemetry_percentiles_and_empty(tmp_path):
    out = tmp_path / "out"
    s6.export_assets([job(), job("j2", wpm=(300.0, 400.0), problems=[problem()]), job()], out)
    data = PacingTelemetry.model_validate_json((out / "pacing_telemetry.json").read_text(encoding="utf-8"))
    assert data.recommended_wpm_range == (250, 325) and data.total_videos_processed == 2
    assert data.total_clean_teaching_minutes == 2.0 and data.avg_pause_after_question_sec == 1.5
    assert data.avg_words_per_turn_by_state == {"TRAP_WARNING": 3}

    report = s6.export_assets([], out, min_sources=0)
    assert json.loads((out / "pacing_telemetry.json").read_text())["recommended_wpm_range"] == [0, 0]
    assert not (out / "isomorphic_problems.json").exists() and report.warnings


@pytest.mark.parametrize("target", ["chroma", "swap"])
def test_failure_keeps_old_export(tmp_path, monkeypatch, target):
    out = tmp_path / "out"
    s6.export_assets(two_jobs(), out)
    before = snapshot(out)

    def boom(*args, **kwargs):
        raise OSError("boom")

    if target == "chroma":
        monkeypatch.setattr(s6, "_write_chroma", boom)
    else:
        real = s6.os.replace
        monkeypatch.setattr(s6.os, "replace", lambda a, b: boom() if ".new-" in str(a) else real(a, b))
    with pytest.raises(OSError):
        s6.export_assets([job()], out)
    assert snapshot(out) == before
    assert [p.name for p in tmp_path.iterdir()] == ["out"]


def test_stage_writes_only_into_job_workspace(tmp_path):
    settings = make_test_settings(tmp_path)
    data = job()
    context = SimpleNamespace(
        settings=settings,
        artifacts={
            "s1_asr_prosody": data.asr,
            "s4_extract_pedagogy": SimpleNamespace(segments=data.segments),
            "s5_verify_sanitize": data.assets,
        },
        require_job=lambda: SimpleNamespace(job_id="j1"),
        stage_artifact_path=lambda name: settings.artifacts_dir / "j1" / f"{name}.json",
    )
    s6.IndexExportStage().execute(context)
    assert (settings.artifacts_dir / "j1" / "export" / "style_cards.json").exists()
    assert not settings.distilled_output_dir.exists()


@pytest.mark.parametrize("failures", [3, None])  # None: the second rename never succeeds.
def test_locked_rename_is_retried_then_restores_old_export(tmp_path, monkeypatch, failures):
    out = tmp_path / "out"
    s6.export_assets(two_jobs(), out)
    before = snapshot(out)
    real, tries, waits = s6.os.replace, [], []

    def locked(source, target):
        if ".new-" in str(source):
            tries.append(1)
            if failures is None or len(tries) <= failures:
                raise PermissionError(5, "locked")
        real(source, target)

    monkeypatch.setattr(s6.os, "replace", locked)
    if failures is None:
        with pytest.raises(PermissionError):
            s6.export_assets([job()], out, sleep=waits.append)
        assert snapshot(out) == before and waits == list(s6.RENAME_RETRY_DELAYS)
    else:
        s6.export_assets([job()], out, sleep=waits.append)
        assert snapshot(out) != before and len(waits) == failures
    assert sum(s6.RENAME_RETRY_DELAYS) <= 2.0
    assert [p.name for p in tmp_path.iterdir()] == ["out"]
