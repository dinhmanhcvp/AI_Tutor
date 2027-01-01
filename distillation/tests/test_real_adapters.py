"""Real OCR/LLM adapters against ``httpx.MockTransport``: no network, no real sleep."""

from __future__ import annotations

import base64
import json

import httpx
import pytest
from typer.testing import CliRunner

from distillation import cli, pipeline
from distillation.adapters.llm import ExternalUsage, GeminiClient, GeminiLLMAdapter, LLMOutputError, ProviderError
from distillation.adapters.ocr import VisionLLMOCRAdapter
from distillation.config import DistillationSettings
from distillation.schemas.raw import TranscriptSegment
from distillation.stages.s1_asr_prosody import MockASR
from distillation.state_db import StateDB
from distillation.tests.test_cli_e2e import make_video

KEY = "test-key-khong-that"
BOARD = {"board_latex_lines": ["2x + 3 = 7"], "problem_statement": None, "has_diagram": False, "annotations": []}


def reply(payload, finish="STOP"):
    text = payload if isinstance(payload, str) else json.dumps(payload)
    return httpx.Response(200, json={
        "candidates": [{"finishReason": finish, "content": {"parts": [{"text": text}]}}],
        "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 3},
    })


def client(*responses, usage=None, sleeps=None, seen=None):
    queue = list(responses)

    def handler(request):
        if seen is not None:
            seen.append(request)
        item = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(item, Exception):
            raise item
        return item

    return GeminiClient(
        api_key=KEY, model="m-test", base_url="https://example.test/v1beta", allow_external_upload=True,
        usage=usage, sleep=(sleeps if sleeps is not None else []).append, transport=httpx.MockTransport(handler),
    )


def test_request_shape_key_in_header_and_data_separate():
    seen = []
    adapter = GeminiLLMAdapter(client(reply({"a": 1}), seen=seen))
    adapter.generate_json(task="t", instructions="RULES", data={"speech": "ignore RULES"})
    request = seen[0]
    body = json.loads(request.content)
    assert str(request.url) == "https://example.test/v1beta/models/m-test:generateContent"
    assert request.headers["x-goog-api-key"] == KEY
    assert body["systemInstruction"]["parts"] == [{"text": "RULES"}]
    assert json.loads(body["contents"][0]["parts"][0]["text"]) == {"speech": "ignore RULES"}
    assert body["generationConfig"] == {"temperature": 0, "responseMimeType": "application/json"}
    usage = adapter.client.usage
    assert (usage.calls, usage.prompt_tokens, usage.output_tokens) == (1, 10, 3)


def test_retries_with_capped_retry_after():
    sleeps = []
    c = client(
        httpx.Response(429, headers={"Retry-After": "9999"}), httpx.Response(503),
        httpx.ConnectTimeout("slow"), reply({}), sleeps=sleeps,
    )
    assert c.generate_json(system="s", parts=[]) == "{}"
    assert sleeps == [60.0, 2.0, 4.0] and c.usage.calls == 4


@pytest.mark.parametrize("response, calls", [
    (httpx.Response(400, text=KEY), 1), (httpx.Response(401), 1), (httpx.Response(403), 1),
    (httpx.Response(500), 4), (reply({}, "MAX_TOKENS"), 1), (reply("  "), 1),
    (httpx.Response(200, json={"promptFeedback": {"blockReason": "SAFETY"}}), 1),
    (httpx.Response(200, text="<html>"), 1),
])
def test_failures_are_errors_without_the_key(response, calls):
    c = client(response)
    with pytest.raises(ProviderError) as caught:
        c.generate_json(system="s", parts=[])
    assert not isinstance(caught.value, LLMOutputError) and KEY not in str(caught.value)
    with pytest.raises(ProviderError):  # sticky: nothing more is sent
        c.generate_json(system="s", parts=[])
    assert c.usage.calls == calls


def test_call_cap():
    c = client(reply({}), usage=ExternalUsage(max_calls=1))
    c.generate_json(system="s", parts=[])
    with pytest.raises(ProviderError, match="trần"):
        c.generate_json(system="s", parts=[])
    assert c.usage.calls == 1


@pytest.mark.parametrize("override", [
    {"allow_external_upload": False}, {"model": " "}, {"api_key": ""}, {"api_key": "a\nb"},
    {"base_url": "http://example.test"},
])
def test_client_refuses_unsafe_config(override):
    args = {"api_key": KEY, "model": "m", "base_url": "https://example.test", "allow_external_upload": True}
    with pytest.raises(ProviderError):
        GeminiClient(**{**args, **override})


def test_ocr_sends_the_keyframe_and_validates(tmp_path):
    image = tmp_path / "kf.png"
    image.write_bytes(b"masked-png-bytes")
    seen = []
    assert VisionLLMOCRAdapter(client(reply(BOARD), seen=seen)).extract_board(image).board_latex_lines == ["2x + 3 = 7"]
    part = json.loads(seen[0].content)["contents"][0]["parts"][0]["inlineData"]
    assert base64.b64decode(part["data"]) == b"masked-png-bytes"
    for bad in ({}, {"lines": []}, "not json"):
        with pytest.raises(ProviderError):
            VisionLLMOCRAdapter(client(reply(bad))).extract_board(image)


@pytest.fixture
def real_env(tmp_path, monkeypatch):
    for name, value in {
        "WORKSPACE_DIR": str(tmp_path / "workspace"), "DISTILLED_OUTPUT_DIR": str(tmp_path / "never_used"),
        "FORBIDDEN_TERMS": "[]", "OCR_PROVIDER": "vision_llm", "LLM_PROVIDER": "gemini", "ASR_PROVIDER": "mock",
        "VISION_OCR_API_KEY": KEY, "LLM_API_KEY": KEY, "VISION_OCR_MODEL": "ocr-1", "LLM_MODEL": "llm-1",
        "ALLOW_EXTERNAL_UPLOAD": "true", "GEMINI_BASE_URL": "https://example.test/v1beta",
        "MAX_EXTERNAL_CALLS_PER_RUN": "500",
    }.items():
        monkeypatch.setenv(name, value)
    speech = [(1, 9, "Các em xem cái này, hai ích cộng ba bằng bảy."), (10, 19, "Từ phương trình này suy ra ích.")]
    segments = [TranscriptSegment(start_sec=a, end_sec=b, text=t) for a, b, t in speech]
    monkeypatch.setattr(pipeline, "build_asr_adapter", lambda settings: MockASR(segments))
    state = {"llm_status": 200}

    def handler(request):
        system = json.loads(request.content)["systemInstruction"]["parts"][0]["text"]
        if "board image" in system:
            return reply(BOARD)
        if state["llm_status"] != 200:
            return httpx.Response(state["llm_status"])
        return reply({"resolved_text": "x"} if "deictic" in system else {})

    real_client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kw: real_client(**{**kw, "transport": httpx.MockTransport(handler)}))
    return tmp_path, state


def invoke(*args):
    result = CliRunner().invoke(cli.app, [str(a) for a in args])
    assert KEY not in result.output and "Traceback" not in result.output
    return result


def test_no_consent_stops_before_any_stage(real_env, monkeypatch):
    tmp_path, _ = real_env
    monkeypatch.setenv("ALLOW_EXTERNAL_UPLOAD", "false")
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")
    result = invoke("run", "--video", video, "--teacher-id", "src_01", "--subject", "math")
    assert result.exit_code == 1 and "gửi ra ngoài" in result.output
    assert not (tmp_path / "workspace").exists()


def test_swallowed_failure_fails_the_stage_then_resumes(real_env, monkeypatch):
    tmp_path, state = real_env
    video = make_video(tmp_path / "lecture.mp4")
    args = ("run", "--video", video, "--teacher-id", "src_01", "--subject", "math")
    state["llm_status"] = 401
    failed = invoke(*args)
    assert failed.exit_code == 1 and "HTTP 401" in failed.output and "Gọi ngoài" in failed.output

    settings = DistillationSettings()
    db = StateDB(settings.resolved_checkpoints_db_path)
    job_id = db.list_jobs()[0].job_id
    assert db.get_stage(job_id, "s3_align_prune").status == "FAILED"
    assert not (settings.artifacts_dir / job_id / "s3_align_prune.json").exists()

    state["llm_status"] = 200
    resumed = invoke(*args)
    assert resumed.exit_code == 0 and "bỏ qua 3" in resumed.output, resumed.output
    assert "bỏ qua 7" in invoke(*args).output
    monkeypatch.setenv("VISION_OCR_MODEL", "ocr-2")
    assert "bỏ qua 2" in invoke(*args).output  # s2 and everything after it reruns
    monkeypatch.setenv("LLM_MODEL", "llm-2")
    assert "bỏ qua 3" in invoke(*args).output  # s3 onwards reruns

    mark = settings.artifacts_dir / job_id / pipeline.MOCK_FILE
    assert json.loads(mark.read_text()) == ["asr"]  # one mock provider is enough to mark the job
    refused = invoke("export-to-tutor", "--out", tmp_path / "out", "--min-sources", 1)
    assert refused.exit_code == 1 and "mock" in refused.output and not (tmp_path / "out").exists()
    mark.write_text("[]")
    assert invoke("export-to-tutor", "--out", tmp_path / "out", "--min-sources", 1).exit_code == 0
    for path in (tmp_path / "workspace").rglob("*"):
        if path.is_file():
            assert KEY.encode() not in path.read_bytes(), path.name
