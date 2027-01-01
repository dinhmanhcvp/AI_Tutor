"""core-p3f: command results, late-join snapshots, skip, labels, START choices, short link."""

import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from app.adapters.llm.mock_llm import MockLLMAdapter
from app.adapters.stage.websocket_stage import WebSocketStage
from app.adapters.tts.mock_tts import MockTTSAdapter
from app.adapters.chat.mock_sim import MockChatSimulator
from app.agents.tutor_persona_agent import TutorPersonaAgent, _label
from app.core.clock import VirtualClock
from app.core.session_manager import SessionError, SessionManager
from app.main import create_app
from app.schemas.timeline import BoardAction, TimelineBlock
from app.schemas.ws_events import OperatorCommandPayload
from tests.conftest import SAMPLE_BANK_PATH
from tests.test_ws_hub import ORIGIN, TOKEN, FakeSocket, event, login, make_block, make_settings, spin

BANK = json.loads(SAMPLE_BANK_PATH.read_text(encoding="utf-8"))
IDS = [p["problem_id"] for p in BANK["problems"]]


def until(ws, name):
    while (message := ws.receive_json())["event"] != name:
        pass
    return message["payload"]


def test_command_result_goes_to_the_sender_only(tmp_path):
    with TestClient(create_app(make_settings(tmp_path))) as client:
        with client.websocket_connect("/ws/studio", headers=ORIGIN) as one:
            login(one)
            with client.websocket_connect("/ws/studio", headers=ORIGIN) as two:
                login(two)
                until(two, "STUDIO_SNAPSHOT")
                one.send_text(event("OPERATOR_COMMAND", command="PAUSE", request_id="r1"))
                result = until(one, "COMMAND_RESULT")
                assert result["request_id"] == "r1" and result["ok"] is False and result["reason"]
                one.send_text(event("OPERATOR_COMMAND", command="RM_RF", request_id="r2"))
                assert until(one, "COMMAND_RESULT")["ok"] is False
                one.send_text(event("OPERATOR_COMMAND", command="START", request_id="r3"))
                assert until(one, "COMMAND_RESULT") == {"request_id": "r3", "ok": True}
                one.send_text(event("OPERATOR_COMMAND", command="SKIP_CLUSTER", target_id="nope", request_id="r4"))
                assert until(one, "COMMAND_RESULT")["ok"] is False
                two.send_text("{")
                while (message := two.receive_json())["event"] != "ERROR":
                    assert message["event"] != "COMMAND_RESULT"


def test_studio_snapshot_while_running_and_after(tmp_path):
    async def main():
        clock = VirtualClock()
        hub = WebSocketStage(clock, max_queue=100_000)
        manager = SessionManager(
            make_settings(tmp_path), hub, clock,
            chat_factory=lambda _s, c: MockChatSimulator(c, seed=1),
            tts_factory=lambda _s, c: MockTTSAdapter(c),
            llm_factory=lambda _s: MockLLMAdapter(),
        )
        assert manager.snapshot()["ended"] is None and manager.snapshot()["started_at_ms"] is None
        manager.start([IDS[1]], "TRAP_HUNT")
        triage = manager.harness.triage_engine
        triage.enqueue_for_mentor("bài khó", "off_topic", "a")
        triage.enqueue_for_mentor("...", "urgent_wellbeing", "b", urgent=False)
        for i in range(60):
            triage._record_moderation_block(
                __import__("app.schemas.comment", fromlist=["x"]).RawChatComment(
                    comment_id=f"c{i}", user_id="u", author_name="n", raw_text="x", timestamp_ms=1, platform="mock"
                ),
                "r", "url_link",
            )
        await manager.command(OperatorCommandPayload(command="SET_MENTOR_APPROVAL", enabled=True))
        manager.harness.fsm.start()
        await manager.command(OperatorCommandPayload(command="PAUSE"))
        live = manager.snapshot()
        assert live["paused"] and live["approval"] is True and live["started_at_ms"] == 0
        assert live["mentor"][0]["reason"] == "urgent_wellbeing"
        assert len(live["blocked"]) == 50 and live["blocked_total"] == 60
        assert [p.problem_id for p in manager.harness.problems] == [IDS[1]]
        manager.task.cancel()
        await asyncio.wait({manager.task})
        manager.task = None
        manager.start()

        async def wait():
            await manager.task

        await clock.run(wait())
        done = manager.snapshot()
        assert done["ended"]["status"] == "completed" and done["started_at_ms"] is None and not done["paused"]

    asyncio.run(main())


@pytest.mark.parametrize(
    "ids,match", [(["khong-co"], "Không có đề"), ([IDS[0], IDS[0]], "hai lần"), ([IDS[1]], "chưa kiểm chứng")]
)
def test_start_refuses_bad_choices(tmp_path, ids, match):
    bank = json.loads(json.dumps(BANK))
    bank["problems"][1]["verified"] = False
    path = tmp_path / "bank.json"
    path.write_text(json.dumps(bank), encoding="utf-8")

    async def main():
        clock = VirtualClock()
        manager = SessionManager(make_settings(tmp_path, problem_bank_path=path), WebSocketStage(clock), clock)
        with pytest.raises(SessionError, match=match):
            manager.start(ids)
        assert not manager.running
        manager.start([IDS[0]], "EXAM_WALKTHROUGH")  # an unpicked unverified problem does not block
        assert manager.harness.stream_mode == "EXAM_WALKTHROUGH"
        assert manager.settings.stream_mode == "TRAP_HUNT"
        manager.task.cancel()
        await asyncio.wait({manager.task})

    asyncio.run(main())


def test_problem_list_needs_the_studio_code(tmp_path):
    with TestClient(create_app(make_settings(tmp_path, studio_token="mã"))) as client:
        good = {"authorization": "Bearer mã".encode()}
        body = client.get("/api/problems", headers=good).json()
        assert body["stream_mode"] == "TRAP_HUNT" and [p["problem_id"] for p in body["problems"]] == IDS
        assert set(body["problems"][0]) == {"problem_id", "statement_latex", "subject", "verified"}
        for headers in ({}, {"authorization": "Bearer sai"}, {"authorization": "Basic x"}):
            assert client.get("/api/problems", headers=headers).status_code == 401
        assert client.get("/api/problems", headers={**good, "origin": "https://evil.test"}).status_code == 403
    with TestClient(create_app(make_settings(tmp_path, studio_token=""))) as client:
        assert client.get("/api/problems", headers={"authorization": "Bearer "}).status_code == 401


def test_short_link_redirects_to_the_check_page(tmp_path):
    with TestClient(create_app(make_settings(tmp_path))) as client:
        reply = client.get("/api/c/2", follow_redirects=False)
        assert reply.status_code == 307 and reply.headers["location"] == f"/check?problem_id={IDS[1]}"
        assert client.get("/api/c/0").status_code == client.get("/api/c/99").status_code == 404


def test_cta_carries_and_speaks_the_short_link(sample_problem_bank):
    agent, problem = TutorPersonaAgent(), sample_problem_bank.problems[0]
    [plain] = agent.build_conversion_cta_blocks(problem)
    assert "short_url" not in plain.board_actions[1].args and "đường dẫn" not in plain.speech_text
    agent.check_links = {problem.problem_id: "lop.example/c/1"}
    [block] = agent.build_conversion_cta_blocks(problem)
    assert block.board_actions[1].args["short_url"] == "lop.example/c/1"
    assert "mã QR" in block.speech_text and "đường dẫn ngắn" in block.speech_text


def test_label_cuts_between_words():
    text = "Bắt buộc đặt điều kiện không âm cho vế phải trước khi bình phương hai vế."
    cut = _label(text)
    assert cut.endswith("…") and len(cut) <= 49 and text.startswith(cut[:-1] + " ")
    assert _label("ngắn") == "ngắn" and _label("a" * 60) == "a" * 48 + "…"


def board_block(block_id, *actions):
    return TimelineBlock(
        block_id=block_id, state="STEP_BY_STEP_SOLUTION", tts_text="x", display_text="x", audio_url="/media/tts/x.mp3",
        duration_ms=1000, board_actions=[BoardAction(tool=tool, args=args) for tool, args in actions],
    )


def test_late_stage_gets_the_board_and_skip_silences_it():
    async def main():
        hub = WebSocketStage(VirtualClock())
        hub.begin_session("s1")
        await hub.push_block(board_block("p", ("board_set_problem", {"problem_id": "x"})))
        for i in ("s1", "s2", "s1"):  # s1 replayed after a fallback: kept once
            await hub.push_block(board_block(i, ("board_render_step", {"step_id": i, "latex": "x"})))
        await hub.push_event("PLAYBACK_STOPPED", {"block_id": "s1"})
        ws, studio = FakeSocket(), FakeSocket()
        clients = [hub.connect(ws, "stage"), hub.connect(studio, "studio")]
        await spin()
        assert ws.events() == ["FSM_STATE_CHANGED", "STAGE_SNAPSHOT"]  # the stopped block is not replayed
        assert [a["tool"] for a in ws.sent[1]["payload"]["actions"]] == ["board_set_problem"] + ["board_render_step"] * 2
        assert "STAGE_SNAPSHOT" not in studio.events()
        await hub.push_event("FSM_STATE_CHANGED", {"to_state": "OUTRO_SUMMARY"})
        late = FakeSocket()
        clients.append(hub.connect(late, "stage"))
        await spin()
        assert "STAGE_SNAPSHOT" not in late.events()
        for client in clients:
            hub.disconnect(client)

    asyncio.run(main())


def test_skip_tells_the_stage_to_stop_the_block_on_air(tmp_path):
    async def main():
        clock = VirtualClock()
        hub = WebSocketStage(clock, max_queue=100_000)
        manager = SessionManager(
            make_settings(tmp_path), hub, clock,
            chat_factory=lambda _s, c: MockChatSimulator(c, seed=1),
            tts_factory=lambda _s, c: MockTTSAdapter(c),
            llm_factory=lambda _s: MockLLMAdapter(),
        )
        ws = FakeSocket()
        client = hub.connect(ws, "stage")
        manager.start()
        await clock.run(clock.sleep(1.0))
        playing = manager.harness.choreographer.active_block.block_id
        await manager.command(OperatorCommandPayload(command="SKIP_STEP"))
        await spin()
        stop = next(m for m in ws.sent if m["event"] == "PLAYBACK_STOPPED")
        assert stop["payload"] == {"block_id": playing}
        manager.task.cancel()
        await asyncio.wait({manager.task})
        hub.disconnect(client)

    asyncio.run(main())
