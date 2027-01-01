"""core-p4d: VieNeu worker process, sentence cache, reading ahead, slow voice on air."""

import asyncio
import os
import sys
import time
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.adapters.chat.mock_sim import MockChatSimulator
from app.adapters.llm.mock_llm import MockLLMAdapter
from app.adapters.stage.mock_stage import SimulatedStage
from app.adapters.stage.websocket_stage import WebSocketStage
from app.adapters.tts.mock_tts import MockTTSAdapter
from app.adapters.tts.vieneu_adapter import AHEAD, AIR, VieneuEngine, VieneuError, VieneuTTSAdapter, split_sentences
from app.adapters.tts.base import prepare_tts_text
from app.core.audio_choreographer import FILLER_LINES, AudioChoreographer, BlockSpec
from app.core.clock import RealClock, VirtualClock
from app.core.session_manager import SessionError, SessionManager
from app.main import create_app
from app.schemas.ws_events import OperatorCommandPayload
from tests.test_studio_state import IDS, until
from tests.test_ws_hub import ORIGIN, FakeSocket, event, login, make_settings

WORKER = Path(__file__).with_name("fake_vieneu_worker.py")


class Rig:
    def __init__(self, tmp_path):
        self.dir, self.engines = tmp_path, []

    def engine(self, mode="ok", **kw):
        command = [sys.executable, str(WORKER), str(self.dir), mode]
        self.engines.append(VieneuEngine(command, self.dir / "tts" / "vieneu", "Hải Đăng\0int8", **kw))
        return self.engines[-1]

    def lines(self, name):
        path = self.dir / name
        return path.read_text(encoding="utf-8").splitlines() if path.exists() else []


@pytest.fixture
def rig(tmp_path):
    rig = Rig(tmp_path)
    yield rig
    (tmp_path / "go").touch()
    for engine in rig.engines:
        engine.close()
        assert engine._proc is None and not engine._thread.is_alive()


async def until_true(check):
    for _ in range(2000):
        if check():
            return
        await asyncio.sleep(0.005)
    raise AssertionError("timed out")


@pytest.mark.parametrize("text,parts", [
    ("Gia tốc là 3.5 mét. Vậy lực bằng 2,5 niu tơn! Các em thấy đúng không?", 3),
    ("Bước 1. Điều kiện xác định của căn thức. Ta có biến đổi sau đây.", 2),
    ("không có dấu câu", 1),
    ("Chờ đã... Các em nhìn lên bảng nhé. Xong.", 1),
])
def test_split_keeps_every_character(text, parts):
    got = split_sentences(text)
    assert " ".join(got) == text and len(got) == parts
    assert not any(s.endswith("3.") or s.endswith("2,") for s in got)


def test_block_is_joined_from_cached_sentences(rig):
    async def main():
        tts = VieneuTTSAdapter(rig.engine())
        first = await tts.synthesize("b1", "Câu thứ nhất ở đây. Câu thứ hai ở đây.")
        assert first.duration_ms == 100 + 250 + 100
        path = rig.dir / "tts" / first.audio_url.removeprefix("/media/tts/")
        with wave.open(str(path)) as wav:
            assert wav.getnframes() * 1000 / wav.getframerate() == first.duration_ms
        await tts.synthesize("b2", "Câu thứ hai ở đây. Câu thứ ba ở đây.")
        assert (await tts.synthesize("b3", "Câu thứ nhất ở đây. Câu thứ hai ở đây.")).audio_url == first.audio_url
        # a second server run reuses the files
        again = VieneuTTSAdapter(rig.engine())
        await again.synthesize("b1", "Câu thứ nhất ở đây. Câu thứ ba ở đây.")

    asyncio.run(main())
    assert rig.lines("read.txt") == ["Câu thứ nhất ở đây.", "Câu thứ hai ở đây.", "Câu thứ ba ở đây."]
    assert not list(rig.dir.rglob("*.part")) + list(rig.dir.rglob("*.tmp"))


def test_worker_that_dies_or_prints_garbage(rig):
    async def main():
        tts = VieneuTTSAdapter(rig.engine())
        await tts.synthesize("b1", "Câu này chết một lần thôi.")
        await tts.synthesize("b2", "Câu này in ra rác trước.")
        with pytest.raises(VieneuError, match="không đọc được"):
            await tts.synthesize("b3", "Câu này gặp lỗi nhé.")
        assert len(rig.lines("starts.txt")) == 2
        with pytest.raises(VieneuError, match="dừng đột ngột"):
            await tts.synthesize("b4", "Câu này luôn chết một.")
        await tts.synthesize("b5", "Câu thường vẫn đọc được.")  # one bad sentence does not end the voice
        for i in (6, 7):
            with pytest.raises(VieneuError):
                await tts.synthesize("b", f"Câu này luôn chết số {i}.")
        starts = len(rig.lines("starts.txt"))
        with pytest.raises(VieneuError):
            await tts.synthesize("b8", "Câu thường thứ hai nhé.")
        assert len(rig.lines("starts.txt")) == starts  # restarts are limited
        tts.engine.begin_session()
        await tts.synthesize("b9", "Câu thường thứ hai nhé.")

    asyncio.run(main())


def test_hung_worker_is_replaced(rig):
    async def main():
        tts = VieneuTTSAdapter(rig.engine(sentence_timeout_sec=-7.0))  # 0.3 s per character on top
        started = time.monotonic()
        await tts.synthesize("b1", "Câu này treo một lần thôi.")
        assert time.monotonic() - started < 10 and len(rig.lines("starts.txt")) == 2

    asyncio.run(main())


def test_cancelled_caller_still_fills_the_cache_and_readers_share(rig):
    async def main():
        tts = VieneuTTSAdapter(rig.engine())
        slow = "Câu này rất là chậm nhé."
        first = asyncio.create_task(tts.synthesize("b1", slow))
        await until_true(lambda: rig.lines("read.txt"))
        with pytest.raises(asyncio.TimeoutError):
            await RealClock().wait_for(first, 0.01)
        one, two = (asyncio.create_task(tts.synthesize(b, slow)) for b in ("b2", "b3"))
        await asyncio.sleep(0.02)
        one.cancel()
        ahead = asyncio.create_task(tts.engine.speak("Câu đọc sẵn để sau.", AHEAD))
        gone = asyncio.create_task(tts.engine.speak("Câu không ai cần nữa.", AIR))
        await asyncio.sleep(0.02)
        gone.cancel()
        urgent = asyncio.create_task(tts.engine.speak("Câu sắp phát ngay đây.", AIR))
        await asyncio.sleep(0.02)
        (rig.dir / "go").touch()
        await asyncio.gather(two, ahead, urgent)
        assert one.cancelled()
        assert rig.lines("read.txt") == [slow, "Câu sắp phát ngay đây.", "Câu đọc sẵn để sau."]

    asyncio.run(main())


def test_cache_limit_spares_the_running_session(rig):
    async def main():
        tts = VieneuTTSAdapter(rig.engine(max_cache_bytes=45_000))  # a 100 ms file takes about 9.6 kB
        await tts.synthesize("b1", "Câu cũ nhất của buổi trước.")
        tts = VieneuTTSAdapter(tts.engine)
        old = {p.name for p in tts.engine.cache_dir.iterdir()}
        for path in tts.engine.cache_dir.iterdir():
            os.utime(path, (1, 1))
        for i in range(4):
            await tts.synthesize("b", f"Câu mới của buổi này số {i}.")
        left = {p.name for p in tts.engine.cache_dir.iterdir()}
        assert not old & left and len(left) == 8  # over the limit, yet nothing of this session is gone

    asyncio.run(main())


def test_close_during_a_sentence_leaves_no_process(rig):
    async def main():
        tts = VieneuTTSAdapter(rig.engine())
        task = asyncio.create_task(tts.synthesize("b1", "Câu này rất là chậm nhé."))
        await until_true(lambda: rig.lines("read.txt"))
        proc = tts.engine._proc
        await asyncio.to_thread(tts.engine.close)
        with pytest.raises(VieneuError):
            await task
        assert proc.poll() is not None
        with pytest.raises(VieneuError):
            await tts.synthesize("b2", "Câu sau khi đã tắt.")

    asyncio.run(main())


def test_real_worker_script_exits_when_the_server_dies():
    import subprocess

    script = Path(__file__).parents[1] / "scripts" / "vieneu_worker.py"
    proc = subprocess.Popen([sys.executable, str(script), "x", "int8"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL)
    proc.stdin.close()
    assert b"ready" not in proc.stdout.read()
    proc.wait(timeout=20)
    proc.stdout.close()


# ---------------------------------------------------------------- session: START, progress, cancel, refusal
def server(rig, mode):
    settings = make_settings(rig.dir)
    hub = WebSocketStage(RealClock())
    manager = SessionManager(settings, hub, RealClock(), tts_factory=lambda _s, _c: VieneuTTSAdapter(rig.engine(mode)))
    return TestClient(create_app(settings, stage=hub, manager=manager))


def test_start_reads_ahead_then_airs(rig):
    with server(rig, "ok") as client, client.websocket_connect("/ws/studio", headers=ORIGIN) as ws:
        login(ws)
        ws.send_text(event("OPERATOR_COMMAND", command="START", problem_ids=[IDS[0]], request_id="r"))
        seen = []
        while (message := ws.receive_json())["event"] != "TIMELINE_BLOCK":
            if message["event"] == "VOICE_PREPARING":
                seen.append(message["payload"])
        assert seen[0] == {"active": True, "done": 0, "total": 0} and seen[-1] == {"active": False, "reason": ""}
        assert seen[-2]["done"] == seen[-2]["total"] > 10
        assert message["payload"]["audio_url"].startswith("/media/tts/vieneu/b_")
        assert client.get(message["payload"]["audio_url"]).content[:4] == b"RIFF"
    assert not any("lượt vote" in s or "phần trăm các" in s for s in rig.lines("read.txt"))


def test_operator_cancels_reading_ahead(rig, monkeypatch):
    monkeypatch.setattr("app.core.stream_harness.FILLER_LINES", ("Câu này rất là chậm nhé.",))
    with server(rig, "ok") as client, client.websocket_connect("/ws/studio", headers=ORIGIN) as ws:
        login(ws)
        ws.send_text(event("OPERATOR_COMMAND", command="START", request_id="r"))
        while until(ws, "VOICE_PREPARING")["total"] == 0:
            pass
        with client.websocket_connect("/ws/studio", headers=ORIGIN) as late:
            login(late)
            snap = until(late, "STUDIO_SNAPSHOT")
            assert snap["preparing"]["total"] > 10 and snap["started_at_ms"] is None
        ws.send_text(event("OPERATOR_COMMAND", command="SKIP_STEP", request_id="s"))
        while (result := until(ws, "COMMAND_RESULT"))["request_id"] != "s":
            pass
        assert "chuẩn bị" in result["reason"]
        ws.send_text(event("OPERATOR_COMMAND", command="END_SESSION", request_id="e"))
        assert until(ws, "VOICE_PREPARING") == {"active": False, "reason": ""}
        assert until(ws, "COMMAND_RESULT") == {"request_id": "e", "ok": True}
        assert client.get("/health").json()["session_running"] is False
        assert not list(rig.dir.glob("exports/*"))


def test_missing_model_or_environment_refuses_in_plain_words(rig):
    with server(rig, "fatal") as client, client.websocket_connect("/ws/studio", headers=ORIGIN) as ws:
        login(ws)
        ws.send_text(event("OPERATOR_COMMAND", command="START"))
        while (payload := until(ws, "VOICE_PREPARING"))["active"]:
            pass
        assert payload["reason"] == "Chưa dùng được giọng VieNeu-TTS: chưa tải đủ model."
    settings = make_settings(rig.dir, tts_provider="vieneu", vieneu_python="khong/co/python.exe")
    manager = SessionManager(settings, WebSocketStage(RealClock()), RealClock())
    with pytest.raises(SessionError, match="^Chưa dùng được giọng VieNeu-TTS: .*VIENEU_PYTHON"):
        manager.start()


# ---------------------------------------------------------------- a voice ten times slower than the limit
class SlowTTS(MockTTSAdapter):
    """Cached sentences are instant, any other block takes 24 s of virtual time."""

    def __init__(self, clock):
        super().__init__(clock, latency_sec=0)
        self.cache = set()

    def sentences(self, text):
        return split_sentences(prepare_tts_text(text, self._normalizer))

    async def prewarm(self, sentences, on_progress=None):
        self.cache.update(sentences)

    async def _synthesize_normalized(self, block_id, spoken_text):
        new = set(split_sentences(spoken_text)) - self.cache
        if new:
            await self.clock.sleep(24)
            self.cache |= new
        return await super()._synthesize_normalized(block_id, spoken_text)


def test_slow_voice_never_goes_silent_and_loses_no_answer(tmp_path):
    async def main():
        clock = VirtualClock()
        hub = WebSocketStage(clock, max_queue=100_000)
        socket = FakeSocket()
        hub.connect(socket, "stage")
        manager = SessionManager(
            make_settings(tmp_path), hub, clock,
            chat_factory=lambda _s, c: MockChatSimulator(c, seed=1),
            tts_factory=lambda _s, c: SlowTTS(c),
            llm_factory=lambda _s: MockLLMAdapter(),
        )
        manager.start(IDS[:1])

        async def wait():
            await manager.task

        await clock.run(wait())
        return manager.harness, [m["payload"] for m in socket.sent if m["event"] == "TIMELINE_BLOCK"]

    harness, blocks = asyncio.run(main())
    audio = harness.choreographer
    assert harness.problems_completed == 1
    assert 0 < audio.max_silence_ms <= audio.max_dead_air_ms and audio.total_dead_air_ms == 0
    assert audio.fallback_count > 0 and not any(b["state"] == "SAFE_FALLBACK" for b in blocks)
    waits = [b for b in blocks if "__wait_" in b["block_id"]]
    assert {b["display_text"] for b in waits} <= set(FILLER_LINES)
    # every block that had to wait was then aired, answers included
    aired = [o.block.block_id for o in audio.history if not o.used_fallback]
    assert {b["block_id"].split("__wait_")[0] for b in waits} <= set(aired)
    assert harness.clusters_answered > 0 and any("_qa_" in b for b in aired)
    fixed = [o for o in audio.history if o.block.state == "STEP_BY_STEP_SOLUTION" and "chat" not in o.block.block_id]
    assert fixed and all(o.silence_before_push_ms == 0 for o in fixed)


def _spec(block_id, text):
    return BlockSpec(block_id=block_id, state="COMMENT_QA_WINDOW", display_text=text, speech_text=text)


@pytest.mark.parametrize("abort_after", [1.0, 4.0])  # in the silent wait, and during a filler
def test_skip_or_mute_while_waiting_airs_nothing_of_the_block(abort_after):
    async def drive(clock):
        stage = SimulatedStage(clock=clock, auto_ack=True)
        tts = SlowTTS(clock)
        tts.cache.add(FILLER_LINES[1])
        audio = AudioChoreographer(clock, tts, stage)
        audio.fillers = [await tts.synthesize("f", FILLER_LINES[1])]
        task = asyncio.create_task(audio.play_sequence([_spec("a", "Câu trả lời dài."), _spec("b", "Câu kế tiếp nữa.")]))
        await clock.sleep(abort_after)
        await audio.abort_current_and_clear()
        outcomes = await task
        assert outcomes[-1].finish_reason == "aborted"
        assert all("__wait_" in o.block.block_id for o in audio.history)
        await audio.close()
        await stage.close()

    clock = VirtualClock()
    asyncio.run(clock.run(drive(clock)))


def test_broken_voice_still_shows_the_answer():
    class Broken(MockTTSAdapter):
        async def _synthesize_normalized(self, block_id, spoken_text):
            raise VieneuError("x")

    async def drive(clock):
        stage = SimulatedStage(clock=clock, auto_ack=True)
        filler = await MockTTSAdapter(clock).synthesize("f", FILLER_LINES[0])
        reasons = []
        audio = AudioChoreographer(clock, Broken(clock), stage, on_tts_fallback=lambda _b, r: reasons.append(r))
        audio.fillers, audio.fallback_audio = [filler], filler
        outcome = await audio.play_one(_spec("a", "Đáp án là B nhé các em."))
        assert outcome.block.display_text == "Đáp án là B nhé các em." and outcome.block.audio_url == filler.audio_url
        assert reasons and reasons[0].startswith("tts_error") and audio.max_silence_ms <= 3000
        muted = await audio.play_prebuilt_fallback("m")
        assert muted.audio_url != filler.audio_url  # an emergency mute stays silent
        await audio.close()
        await stage.close()

    clock = VirtualClock()
    asyncio.run(clock.run(drive(clock)))
