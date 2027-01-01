import asyncio
import json

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app.adapters.chat.mock_sim import MockChatSimulator
from app.adapters.llm.mock_llm import MockLLMAdapter
from app.adapters.stage.websocket_stage import WebSocketStage
from app.adapters.tts.mock_tts import MockTTSAdapter
from app.core.clock import VirtualClock
from app.core.session_manager import SessionError, SessionManager
from app.main import ServerSettings, create_app
from app.schemas.timeline import TimelineBlock
from app.schemas.ws_events import OperatorCommandPayload
from tests.conftest import SAMPLE_BANK_PATH

ORIGIN = {"origin": "http://localhost:3000"}
TOKEN = "test-only-tokén"
STUDIO_ONLY = ("MENTOR_QUEUE_UPDATED", "MODERATION_LOG_ADDED", "TRIAGE_QUEUE_UPDATED", "TELEMETRY_UPDATED")


def make_settings(tmp_path, **extra):
    values = dict(
        studio_token=TOKEN, chat_provider="mock", llm_provider="mock", tts_provider="mock",
        stream_mode="TRAP_HUNT", problem_bank_path=SAMPLE_BANK_PATH, sqlite_db_path=tmp_path / "t.sqlite3",
        media_tts_dir=tmp_path / "tts", exports_dir=tmp_path / "exports", distilled_data_dir=tmp_path / "none",
        allowed_origins="https://live.example.test",
    )
    return ServerSettings(_env_file=None, **{**values, **extra})


def make_block(block_id="b1"):
    return TimelineBlock(
        block_id=block_id, state="PRESENT_PROBLEM", tts_text="xin chào", display_text="Xin chào", audio_url="/media/tts/b1.mp3",
        duration_ms=1000,
    )


def event(name, **payload):
    return json.dumps({"event": name, "payload": payload})


@pytest.fixture
def server(tmp_path):
    hub = WebSocketStage(VirtualClock())
    with TestClient(create_app(make_settings(tmp_path), stage=hub, auth_timeout_sec=5)) as client:
        yield client, hub


def login(ws, token=TOKEN):
    ws.send_text(event("AUTH", token=token))
    return ws


class FakeSocket:
    def __init__(self, hang=False):
        self.hang, self.sent = hang, []

    async def send_text(self, text):
        if self.hang:
            await asyncio.Event().wait()
        self.sent.append(json.loads(text))

    def events(self):
        return [m["event"] for m in self.sent]


async def spin(n=20):
    for _ in range(n):
        await asyncio.sleep(0)


# ---------------------------------------------------------------- hub
def test_hung_client_is_dropped_without_delaying_others():
    async def main():
        hub = WebSocketStage(VirtualClock(), max_queue=4)
        stuck, good = FakeSocket(hang=True), FakeSocket()
        stuck_client = hub.connect(stuck, "stage")
        good_client = hub.connect(good, "stage")
        await spin()
        for i in range(8):
            await hub.push_event("POLL_UPDATED", {"n": i})
            await spin()
        assert stuck_client in hub.clients  # polls are dropped first
        assert good.events().count("POLL_UPDATED") == 8
        for i in range(4):
            await hub.push_block(make_block(f"b{i}"))
            await spin()
        # every block fits once the polls are gone, none was discarded
        assert [e for e, _ in stuck_client.queue] == ["TIMELINE_BLOCK"] * 4
        await hub.push_event("POLL_UPDATED", {"n": 99})
        assert stuck_client in hub.clients and len(stuck_client.queue) == 4
        await hub.push_block(make_block("last"))
        await spin()
        assert stuck_client not in hub.clients and stuck_client.sender.done()
        assert hub.primary_stage() is good_client
        assert good.sent[-1]["payload"]["block_id"] == "last"
        hub.disconnect(good_client)

    asyncio.run(main())


def test_late_client_gets_snapshot():
    async def main():
        clock = VirtualClock()
        hub = WebSocketStage(clock)
        hub.begin_session("s1")
        await hub.push_event("FSM_STATE_CHANGED", {"to_state": "COUNTDOWN_POLL"})
        await hub.push_event("POLL_UPDATED", {"total_votes": 7})
        await hub.push_block(make_block())
        await clock.advance(0.4)
        ws = FakeSocket()
        client = hub.connect(ws, "stage")
        await spin()
        assert ws.events() == ["FSM_STATE_CHANGED", "POLL_UPDATED", "TIMELINE_BLOCK"]
        assert ws.sent[1]["payload"] == {"total_votes": 7} and ws.sent[2]["payload"]["elapsed_ms"] == 400
        hub.disconnect(client)

    asyncio.run(main())


def test_only_primary_stage_ends_a_block_and_next_one_takes_over():
    async def main():
        hub = WebSocketStage(VirtualClock())
        hub.begin_session("s1")
        done = []
        hub.set_playback_finished_callback(done.append)
        studio, first, second = (hub.connect(FakeSocket(), r) for r in ("studio", "stage", "stage"))
        await hub.push_block(make_block("b1"))
        assert not hub.acknowledge(second, "b1") and not hub.acknowledge(studio, "b1")
        assert not hub.acknowledge(first, "b0") and not hub.acknowledge(first, "b1", "old-session")
        assert hub.acknowledge(first, "b1", "s1") and not hub.acknowledge(first, "b1")
        hub.disconnect(first)
        await hub.push_block(make_block("b2"))
        assert hub.acknowledge(second, "b2")
        assert done == ["b1", "b2"]
        for client in list(hub.clients):
            hub.disconnect(client)

    asyncio.run(main())


# ---------------------------------------------------------------- WebSocket endpoints
def test_two_stages_report_the_same_block(server):
    client, hub = server
    done = []
    hub.set_playback_finished_callback(done.append)
    with client.websocket_connect("/ws/stage", headers=ORIGIN) as one:
        one.receive_json()
        with client.websocket_connect("/ws/stage", headers=ORIGIN) as two:
            two.receive_json()
            client.portal.call(hub.push_block, make_block())
            for ws in (two, one, two, one):
                ws.send_text(event("BLOCK_PLAYBACK_FINISHED", block_id="b1"))
                ws.send_text("{")  # the error reply proves the previous message was handled
                while ws.receive_json()["event"] != "ERROR":
                    pass
    assert done == ["b1"]


def test_stage_never_sees_raw_comments_but_studio_does(server):
    client, hub = server
    with client.websocket_connect("/ws/stage", headers=ORIGIN) as stage:
        with client.websocket_connect("/ws/studio", headers=ORIGIN) as studio:
            login(studio)
            assert studio.receive_json()["event"] == stage.receive_json()["event"] == "FSM_STATE_CHANGED"
            assert studio.receive_json()["event"] == "STUDIO_SNAPSHOT"
            for name in STUDIO_ONLY:
                client.portal.call(hub.push_event, name, {"raw_text": "bí mật"})
            client.portal.call(hub.push_event, "POLL_UPDATED", {"total_votes": 1})
            assert [studio.receive_json()["event"] for _ in range(5)] == [*STUDIO_ONLY, "POLL_UPDATED"]
            assert stage.receive_json()["event"] == "POLL_UPDATED"


@pytest.mark.parametrize(
    "first", [event("AUTH", token="sai"), event("AUTH", token=5), event("AUTH"), "{", "[" * 5000,
              event("OPERATOR_COMMAND", command="START", token=TOKEN)]
)
def test_studio_rejects_bad_auth_without_leaking(server, first):
    client, hub = server
    with client.websocket_connect("/ws/studio", headers=ORIGIN) as ws:
        ws.send_text(first)
        with pytest.raises(WebSocketDisconnect) as closed:
            ws.receive_json()
        assert closed.value.code == 1008
    assert hub.clients == []


def test_studio_auth_deadline_and_empty_token(tmp_path):
    with TestClient(create_app(make_settings(tmp_path), auth_timeout_sec=0)) as client:
        with client.websocket_connect("/ws/studio", headers=ORIGIN) as ws:
            with pytest.raises(WebSocketDisconnect):
                ws.receive_json()
    with TestClient(create_app(make_settings(tmp_path, studio_token=" "))) as client:
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("/ws/studio", headers=ORIGIN):
                pass


@pytest.mark.parametrize("path", ["/ws/stage", "/ws/studio"])
@pytest.mark.parametrize(
    "origin", [None, "null", "https://evil.test", "http://localhost.evil.test", "http://localhost@evil.test", "http://["]
)
def test_foreign_origin_is_refused(server, path, origin):
    with pytest.raises(WebSocketDisconnect):
        with server[0].websocket_connect(path, headers={"origin": origin} if origin else {}):
            pass


def test_allow_listed_origin(server):
    with server[0].websocket_connect("/ws/stage", headers={"origin": "https://live.example.test"}) as ws:
        assert ws.receive_json()["event"] == "FSM_STATE_CHANGED"


def test_bad_messages_get_short_errors_and_keep_the_connection(server):
    client, _ = server
    with client.websocket_connect("/ws/studio", headers=ORIGIN) as ws:
        login(ws).receive_json()
        assert ws.receive_json()["event"] == "STUDIO_SNAPSHOT"
        bad = ["{", "[]", "x" * 9000, event("BLOCK_PLAYBACK_FINISHED", block_id="b1"),
               event("OPERATOR_COMMAND", command="RM_RF"), event("OPERATOR_COMMAND", command="PAUSE")]
        for text in bad:
            ws.send_text(text)
            reply = ws.receive_json()
            assert reply["event"] == "ERROR" and len(reply["payload"]["reason"]) < 100
        ws.send_bytes(b"\x00")
        assert ws.receive_json()["event"] == "ERROR"
    with client.websocket_connect("/ws/stage", headers=ORIGIN) as ws:
        ws.receive_json()
        ws.send_text(event("OPERATOR_COMMAND", command="START"))
        assert ws.receive_json()["event"] == "ERROR"


def test_start_over_websocket_and_shutdown_exports_report(tmp_path):
    with TestClient(create_app(make_settings(tmp_path))) as client:
        with client.websocket_connect("/ws/studio", headers=ORIGIN) as ws:
            login(ws).receive_json()
            ws.send_text(event("OPERATOR_COMMAND", command="START"))
            while ws.receive_json()["event"] != "TIMELINE_BLOCK":
                pass
            assert client.get("/health").json() == {"status": "ok", "session_running": True}
            ws.send_text(event("OPERATOR_COMMAND", command="START"))
            while (message := ws.receive_json())["event"] != "ERROR":
                pass
            assert "Đang có" in message["payload"]["reason"]
    [report] = (tmp_path / "exports").iterdir()
    assert {p.name for p in report.iterdir()} >= {"trace.jsonl", "analytics.json", "recap_lead_magnet.html"}


# ---------------------------------------------------------------- SessionManager (virtual time)
def run_session(tmp_path, *, chat=None, breaker=None):
    """Run one session to its end with no stage ack; returns (studio socket, stage socket, report dir)."""
    bank = json.loads(SAMPLE_BANK_PATH.read_text(encoding="utf-8"))
    bank["problems"] = bank["problems"][:1]
    path = tmp_path / "bank.json"
    path.write_text(json.dumps(bank), encoding="utf-8")

    async def main():
        clock = VirtualClock()
        hub = WebSocketStage(clock, max_queue=100_000)
        manager = SessionManager(
            make_settings(tmp_path, problem_bank_path=path), hub, clock,
            chat_factory=lambda _s, c: chat(c) if chat else MockChatSimulator(c, seed=1),
            tts_factory=lambda _s, c: MockTTSAdapter(c),
            llm_factory=lambda _s: MockLLMAdapter(),
        )
        studio, stage = FakeSocket(), FakeSocket()
        clients = [hub.connect(studio, "studio"), hub.connect(stage, "stage")]
        await manager.command(OperatorCommandPayload(command="START"))
        with pytest.raises(SessionError):
            manager.start()
        if breaker:
            breaker(manager.harness)

        async def wait():
            await manager.task

        await clock.run(wait())
        await spin()
        for client in clients:
            hub.disconnect(client)
        return studio, stage

    studio, stage = asyncio.run(main())
    [report] = (tmp_path / "exports").iterdir()
    return studio, stage, report


def test_full_session_without_stage_ack_completes(tmp_path):
    studio, stage, report = run_session(tmp_path)
    assert studio.events().count("SESSION_ENDED") == stage.events().count("SESSION_ENDED") == 1
    assert studio.sent[-1]["payload"] == {"status": "completed", "report": report.name}
    assert stage.sent[-1]["payload"] == {"status": "completed"}
    assert "MODERATION_LOG_ADDED" in studio.events() and not set(STUDIO_ONLY) & set(stage.events())
    assert json.loads((report / "analytics.json").read_text(encoding="utf-8"))["total_votes"] > 0


def test_crashed_session_reports_to_studio_and_exports(tmp_path):
    def breaker(harness):
        async def boom(_problem):
            raise KeyError("chi tiết nội bộ")

        harness._run_countdown_poll = boom

    studio, stage, report = run_session(tmp_path, breaker=breaker)
    assert studio.sent[-1]["payload"] == {"status": "error", "error": "KeyError", "report": report.name}
    assert stage.sent[-1]["payload"] == {"status": "error"}
    assert "chi tiết nội bộ" not in json.dumps(studio.sent, ensure_ascii=False)
    assert (report / "analytics.json").exists() and (report / "trace.jsonl").exists()


def test_dead_comment_loop_is_reported_once(tmp_path):
    class DeadChat(MockChatSimulator):
        async def fetch_new_comments(self, max_items=100):
            raise OSError("mất mạng")

    studio, stage, _ = run_session(tmp_path, chat=DeadChat)
    assert studio.events().count("ERROR") == 1 and "ERROR" not in stage.events()


def test_start_refuses_unverified_problem(tmp_path):
    bank = json.loads(SAMPLE_BANK_PATH.read_text(encoding="utf-8"))
    bank["problems"][1]["verified"] = False
    path = tmp_path / "bank.json"
    path.write_text(json.dumps(bank), encoding="utf-8")

    async def main():
        clock = VirtualClock()
        manager = SessionManager(make_settings(tmp_path, problem_bank_path=path), WebSocketStage(clock), clock)
        with pytest.raises(SessionError, match=bank["problems"][1]["problem_id"]):
            manager.start()
        assert not manager.running

    asyncio.run(main())


# ---------------------------------------------------------------- REST
def test_check_hides_answers_and_grades(server, sample_problem_bank):
    client, _ = server
    problem = sample_problem_bank.problems[0]
    url = f"/api/check/{problem.problem_id}"
    body = client.get(url).json()
    assert len(body["questions"]) == 3
    assert all(set(q) == {"diag_id", "statement_latex", "options"} for q in body["questions"])

    questions = problem.diagnostic_questions[:3]
    answers = {q.diag_id: q.correct_option for q in questions}
    assert client.post(url, json={"answers": answers}).json()["score"] == 3
    answers[questions[0].diag_id] = questions[0].trap_option
    graded = client.post(url, json={"answers": answers}).json()
    assert graded["score"] == 2
    assert graded["results"][0]["misconception_note"] == questions[0].misconception_note
    assert "misconception_note" not in graded["results"][1]
    answers.popitem()
    assert client.post(url, json={"answers": answers}).status_code == 422


def test_check_404_reasons(tmp_path):
    bank = json.loads(SAMPLE_BANK_PATH.read_text(encoding="utf-8"))
    bank["problems"][0]["diagnostic_questions"].pop()
    path = tmp_path / "bank.json"
    path.write_text(json.dumps(bank), encoding="utf-8")
    with TestClient(create_app(make_settings(tmp_path, problem_bank_path=path))) as client:
        reply = client.get(f"/api/check/{bank['problems'][0]['problem_id']}")
        assert reply.status_code == 404 and "2/3" in reply.json()["detail"]
        assert client.get("/api/check/khong-co").status_code == 404


def test_qr_code_scans_to_the_public_check_page(tmp_path, sample_problem_bank):
    problem_id = sample_problem_bank.problems[0].problem_id
    with TestClient(create_app(make_settings(tmp_path, public_web_url="https://lop.example/"))) as client:
        reply = client.get(f"/api/qr/{problem_id}.png")
        assert reply.status_code == 200 and reply.headers["content-type"] == "image/png"
        image = cv2.imdecode(np.frombuffer(reply.content, np.uint8), cv2.IMREAD_GRAYSCALE)
        assert cv2.QRCodeDetector().detectAndDecode(image)[0] == f"https://lop.example/check?problem_id={problem_id}"
        assert image[:48].min() == 255 and image[:, :48].min() == 255  # quiet zone
        assert client.get("/api/qr/khong-co.png").status_code == 404


def test_media_serves_only_its_folder(server, tmp_path):
    client, _ = server
    (tmp_path / "tts" / "a.mp3").write_bytes(b"mp3")
    (tmp_path / "secret.txt").write_text("x")
    assert client.get("/media/tts/a.mp3").content == b"mp3"
    for path in ("..%2fsecret.txt", "%2e%2e/secret.txt", "..%5csecret.txt"):
        assert client.get(f"/media/tts/{path}").status_code == 404
