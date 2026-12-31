"""VirtualClock tests for AudioChoreographer & TTS normalization guard (tasks/core-p2.md items 2, 4)."""

from __future__ import annotations

import asyncio

import pytest

from app.adapters.stage.mock_stage import SimulatedStage
from app.adapters.tts.base import BaseTTSAdapter, TTSNormalizationError, TTSResult
from app.adapters.tts.mock_tts import MockTTSAdapter
from app.core.audio_choreographer import AudioChoreographer, BlockSpec
from app.core.clock import VirtualClock
from app.schemas.timeline import FORBIDDEN_TTS_CHARS
from app.tools.math_tts_normalizer import VietnameseMathTTSNormalizer
from app.tools.whiteboard_tools import board_render_step


def _spec(block_id: str, text: str) -> BlockSpec:
    return BlockSpec(
        block_id=block_id,
        state="STEP_BY_STEP_SOLUTION",
        problem_id="math9_sqrt_01",
        display_text=text,
        speech_text=text,
    )


def test_prebuffers_next_block_while_current_block_is_playing() -> None:
    async def _scenario() -> None:
        clock = VirtualClock(start_ms=0)

        async def _drive() -> None:
            stage = SimulatedStage(clock=clock, auto_ack=True)
            tts = MockTTSAdapter(clock=clock, latency_sec=0.35, seed=1)
            choreo = AudioChoreographer(
                clock=clock,
                tts_adapter=tts,
                stage_sink=stage,
                prebuffer_size=1,
            )

            specs = [
                _spec("blk_1", "Bước một đặt điều kiện xác định cho phương trình căn thức trên bảng."),
                _spec("blk_2", "Bước hai bình phương hai vế và thu gọn hằng đẳng thức bậc hai."),
                _spec("blk_3", "Bước ba đối chiếu điều kiện để loại nghiệm ngoại lai không thỏa mãn."),
            ]
            choreo.enqueue_many(specs)

            observed_prebuffer_mid_play = False

            async def _inspector() -> None:
                nonlocal observed_prebuffer_mid_play
                while choreo.active_block is None:
                    await clock.sleep(0.05)
                assert choreo.active_block.block_id == "blk_1"
                # Wait 0.6s into blk_1 playback (> 0.35s TTS latency, < blk_1 duration)
                await clock.sleep(0.60)
                assert choreo.active_block is not None
                assert choreo.active_block.block_id == "blk_1"
                assert choreo.is_prebuffered("blk_2") is True
                assert choreo.prebuffer_ready_count == 1
                observed_prebuffer_mid_play = True

            insp_task = asyncio.create_task(_inspector())
            o1 = await choreo.play_next()
            o2 = await choreo.play_next()
            o3 = await choreo.play_next()
            await insp_task
            await choreo.close()
            await stage.close()

            assert observed_prebuffer_mid_play is True
            assert o1 is not None and o2 is not None and o3 is not None
            # Because blk_2 and blk_3 were already pre-buffered while the prior block played,
            # the silence gap before pushing blk_2 and blk_3 is strictly 0 ms!
            assert o2.silence_before_push_ms == 0
            assert o3.silence_before_push_ms == 0

        await clock.run(_drive())

    asyncio.run(_scenario())


def test_advances_on_watchdog_timeout_duration_plus_1500ms_when_ack_lost() -> None:
    async def _scenario() -> None:
        clock = VirtualClock(start_ms=1_000)

        async def _drive() -> None:
            stage = SimulatedStage(clock=clock, auto_ack=True)
            stage.drop_ack_block_ids.add("blk_drop")
            tts = MockTTSAdapter(clock=clock, latency_sec=0.10)
            choreo = AudioChoreographer(
                clock=clock,
                tts_adapter=tts,
                stage_sink=stage,
                playback_grace_ms=1500,
            )

            outcomes = await choreo.play_sequence(
                [
                    _spec("blk_drop", "Câu này trình duyệt bị rớt sự kiện kết thúc âm thanh."),
                    _spec("blk_after", "Hệ thống tự động đẩy câu kế tiếp đúng sau một phẩy năm giây."),
                ]
            )
            await choreo.close()
            await stage.close()

            assert len(outcomes) == 2
            first, second = outcomes
            assert first.finish_reason == "watchdog_timeout"
            assert first.finished_at_ms - first.pushed_at_ms == first.block.duration_ms + 1500
            assert choreo.watchdog_timeouts == 1
            assert second.finish_reason == "playback_finished"
            assert second.pushed_at_ms == first.finished_at_ms

        await clock.run(_drive())

    asyncio.run(_scenario())


def test_ignores_duplicate_and_stale_playback_finished_events() -> None:
    async def _scenario() -> None:
        clock = VirtualClock(start_ms=0)

        async def _drive() -> None:
            stage = SimulatedStage(clock=clock, auto_ack=False)
            tts = MockTTSAdapter(clock=clock, latency_sec=0.05)
            choreo = AudioChoreographer(clock=clock, tts_adapter=tts, stage_sink=stage)
            choreo.enqueue_many(
                [
                    _spec("blk_a", "Câu giảng thứ nhất đang phát trên sân khấu chính."),
                    _spec("blk_b", "Câu giảng thứ hai tiếp nối ngay sau câu thứ nhất."),
                ]
            )

            async def _driver_acks() -> None:
                while choreo.active_block is None or choreo.active_block.block_id != "blk_a":
                    await clock.sleep(0.02)
                # Unknown block ID while blk_a is active -> ignored
                stage.send_ack("blk_nonexistent")
                await clock.sleep(0.50)
                # First valid ack for blk_a -> accepted, transitions to blk_b
                stage.send_ack("blk_a")
                # Immediate duplicate ack for blk_a -> ignored, must NOT finish blk_b!
                stage.send_ack("blk_a")

                while choreo.active_block is None or choreo.active_block.block_id != "blk_b":
                    await clock.sleep(0.02)
                b_detected_ms = clock.now_ms()
                # Late stale ack for blk_a mid-way through blk_b -> ignored
                await clock.sleep(0.40)
                stage.send_ack("blk_a")
                assert choreo.active_block is not None
                assert choreo.active_block.block_id == "blk_b"

                # Now finish blk_b after another 0.80s + send duplicate ack
                await clock.sleep(0.80)
                assert clock.now_ms() - b_detected_ms == 1200
                stage.send_ack("blk_b")
                stage.send_ack("blk_b")
                return clock.now_ms()

            ack_task = asyncio.create_task(_driver_acks())
            out_a = await choreo.play_next()
            out_b = await choreo.play_next()
            ack_b_ms = await ack_task
            await choreo.close()
            await stage.close()

            assert out_a is not None and out_b is not None
            assert out_a.finish_reason == "playback_finished"
            assert out_b.finish_reason == "playback_finished"
            assert out_b.pushed_at_ms == out_a.finished_at_ms
            assert out_b.finished_at_ms == ack_b_ms
            assert choreo.ignored_finished_events == 4

        await clock.run(_drive())

    asyncio.run(_scenario())


def test_tts_error_and_tts_hang_emit_prebuilt_fallback_with_silence_under_3_seconds() -> None:
    async def _scenario() -> None:
        clock = VirtualClock(start_ms=0)

        async def _drive() -> None:
            stage = SimulatedStage(clock=clock, auto_ack=True)
            tts = MockTTSAdapter(
                clock=clock,
                latency_sec=0.15,
                fail_block_ids={"blk_fail"},
                hang_block_ids={"blk_hang"},
            )
            fallback_events: list[tuple[str, str]] = []
            choreo = AudioChoreographer(
                clock=clock,
                tts_adapter=tts,
                stage_sink=stage,
                max_dead_air_ms=3000,
                on_tts_fallback=lambda bid, reason: fallback_events.append((bid, reason)),
            )

            # 1. Provider permanent exception -> airs SAFE_FALLBACK interlude (<3s), retries, then keeps step content
            n0 = len(stage.record.pushed_blocks)
            out_fail = await choreo.play_one(_spec("blk_fail", r"Biểu thức $\sqrt{2x - 1} = x - 2$."))
            first_fail_ms, first_fail_blk = stage.record.pushed_blocks[n0]
            assert first_fail_blk.state == "SAFE_FALLBACK"
            assert first_fail_ms < 3000
            assert out_fail.used_fallback is True
            assert out_fail.attempts_used == 3
            assert out_fail.block.block_id == "blk_fail"
            assert out_fail.block.state == "STEP_BY_STEP_SOLUTION"
            assert out_fail.block.display_text == r"Biểu thức $\sqrt{2x - 1} = x - 2$."
            assert not any(ch in out_fail.block.tts_text for ch in FORBIDDEN_TTS_CHARS)

            # 2. Provider infinite hang (3600s) -> SAFE_FALLBACK interlude pushed strictly < 3000ms, step preserved
            t_before_hang = clock.now_ms()
            n1 = len(stage.record.pushed_blocks)
            out_hang = await choreo.play_one(_spec("blk_hang", r"Phương trình $x^2 - 6x + 5 = 0$."))
            first_hang_ms, first_hang_blk = stage.record.pushed_blocks[n1]
            assert first_hang_blk.state == "SAFE_FALLBACK"
            assert first_hang_ms - t_before_hang < 3000
            assert out_hang.used_fallback is True
            assert out_hang.attempts_used == 3
            assert out_hang.block.block_id == "blk_hang"
            assert out_hang.block.display_text == r"Phương trình $x^2 - 6x + 5 = 0$."
            assert choreo.max_silence_ms < 3000
            assert choreo.total_dead_air_ms == 0
            assert choreo.fallback_count == 2
            assert [bid for bid, _ in fallback_events] == ["blk_fail", "blk_hang"]

            await choreo.close()
            await stage.close()

        await clock.run(_drive())

    asyncio.run(_scenario())


def test_tts_retry_after_fallback_recovers_speech_and_exhaustion_never_loses_board_actions() -> None:
    """Round 2 Bug #1 regression: transient TTS error/hang plays fallback while retrying the same block;
    exhausted retries still push display_text and board_actions in exact step order."""

    class _FlakyRetryTTS(BaseTTSAdapter):
        provider_name = "flaky"

        def __init__(self, clock: VirtualClock) -> None:
            super().__init__()
            self.clock = clock
            self.attempt_counts: dict[str, int] = {}

        async def _synthesize_normalized(self, block_id: str, spoken_text: str) -> TTSResult:
            cnt = self.attempt_counts.get(block_id, 0) + 1
            self.attempt_counts[block_id] = cnt
            if block_id == "blk_s1" and cnt == 1:
                await self.clock.sleep(0.10)
                raise RuntimeError("transient 503 on step 1")
            if block_id == "blk_s2" and cnt == 1:
                # Hang on attempt 1, succeed on attempt 2
                await self.clock.sleep(3600.0)
            if block_id == "blk_s3":
                # Fail all attempts to test degraded board-preserving fallback
                await self.clock.sleep(0.10)
                raise RuntimeError("persistent TTS outage on step 3")
            await self.clock.sleep(0.12)
            return TTSResult(
                block_id=block_id,
                tts_text=spoken_text,
                audio_url=f"/media/tts/{block_id}_v{cnt}.mp3",
                duration_ms=1500,
                provider="flaky",
                latency_ms=120.0,
            )

    async def _scenario() -> None:
        clock = VirtualClock(start_ms=0)

        async def _drive() -> None:
            stage = SimulatedStage(clock=clock, auto_ack=True)
            flaky_tts = _FlakyRetryTTS(clock=clock)
            choreo = AudioChoreographer(
                clock=clock,
                tts_adapter=flaky_tts,
                stage_sink=stage,
                max_dead_air_ms=3000,
                max_tts_attempts=3,
            )

            step_specs = [
                BlockSpec(
                    block_id="blk_s1",
                    state="STEP_BY_STEP_SOLUTION",
                    problem_id="math9_sqrt_01",
                    display_text=r"Bước 1: $x - 2 \ge 0 \Leftrightarrow x \ge 2$",
                    speech_text=r"Bước 1: $x - 2 \ge 0 \Leftrightarrow x \ge 2$",
                    board_actions=[board_render_step("s1", r"x \ge 2", annotation="ĐKXĐ")],
                ),
                BlockSpec(
                    block_id="blk_s2",
                    state="STEP_BY_STEP_SOLUTION",
                    problem_id="math9_sqrt_01",
                    display_text=r"Bước 2: $x^2 - 6x + 5 = 0$",
                    speech_text=r"Bước 2: $x^2 - 6x + 5 = 0$",
                    board_actions=[board_render_step("s2", r"x^2 - 6x + 5 = 0", annotation="Bình phương")],
                ),
                BlockSpec(
                    block_id="blk_s3",
                    state="STEP_BY_STEP_SOLUTION",
                    problem_id="math9_sqrt_01",
                    display_text=r"Bước 3: Nhận $x = 5$, loại $x = 1$",
                    speech_text=r"Bước 3: Nhận $x = 5$, loại $x = 1$",
                    board_actions=[board_render_step("s3", r"x = 5", annotation="Đối chiếu")],
                ),
            ]

            outcomes = await choreo.play_sequence(step_specs)
            await choreo.close()
            await stage.close()

            assert len(outcomes) == 3
            # Step 1 & Step 2 recovered real TTS audio on retry attempt 2 after playing 1 fallback interlude
            assert outcomes[0].used_fallback is False
            assert outcomes[0].attempts_used == 2
            assert outcomes[0].interlude_fallbacks == 1
            assert outcomes[0].block.audio_url == "/media/tts/blk_s1_v2.mp3"

            assert outcomes[1].used_fallback is False
            assert outcomes[1].attempts_used == 2
            assert outcomes[1].interlude_fallbacks == 1
            assert outcomes[1].block.audio_url == "/media/tts/blk_s2_v2.mp3"

            # Step 3 exhausted all 3 attempts, yet kept its exact display_text & board_render_step!
            assert outcomes[2].used_fallback is True
            assert outcomes[2].attempts_used == 3
            assert outcomes[2].interlude_fallbacks == 2
            assert outcomes[2].block.display_text == step_specs[2].display_text

            # Verify whiteboard saw all 3 steps in exact order s1 -> s2 -> s3 and silence stayed < 3s
            rendered_steps = [
                act.args["step_id"]
                for _, blk in stage.record.pushed_blocks
                for act in blk.board_actions
                if act.tool == "board_render_step"
            ]
            assert rendered_steps == ["s1", "s2", "s3"]
            assert choreo.max_silence_ms < 3000
            assert choreo.total_dead_air_ms == 0

        await clock.run(_drive())

    asyncio.run(_scenario())


def test_single_tts_normalization_point_strips_all_latex_and_blocks_leaks() -> None:
    async def _scenario() -> None:
        clock = VirtualClock(start_ms=0)

        async def _drive() -> None:
            tts = MockTTSAdapter(clock=clock, latency_sec=0.01)
            res = await tts.synthesize(
                "blk_latex",
                r"ĐKXĐ: $\sqrt{2x - 1} = \frac{x^2 - 1}{2} \ge 0 \Leftrightarrow x \ge 2$",
            )
            assert not any(ch in res.tts_text for ch in FORBIDDEN_TTS_CHARS)
            assert len(tts.calls) == 1
            assert tts.calls[0].spoken_text == res.tts_text

            # Verify BaseTTSAdapter refuses to call _synthesize_normalized if normalizer leaks LaTeX
            class _BrokenNormalizer(VietnameseMathTTSNormalizer):
                def normalize(self, text: str) -> str:
                    return "lọt ký tự $x^2$ nguy hiểm"

            provider_called = False

            class _SpyTTS(BaseTTSAdapter):
                async def _synthesize_normalized(self, block_id: str, spoken_text: str) -> TTSResult:
                    nonlocal provider_called
                    provider_called = True
                    return TTSResult(
                        block_id=block_id,
                        tts_text=spoken_text,
                        audio_url="/media/tts/spy.mp3",
                        duration_ms=1000,
                        provider="spy",
                    )

            spy_tts = _SpyTTS(normalizer=_BrokenNormalizer())
            with pytest.raises(TTSNormalizationError):
                await spy_tts.synthesize("blk_bad", "$x^2$")
            assert provider_called is False

        await clock.run(_drive())

    asyncio.run(_scenario())
