# core-p2: Core Tutor Phase 2 (Harness, FSM, mô phỏng)

Spec: `MASTER_ARCHITECTURE.md` mục 3, 4, 6.1 (fsm), 6.2, và "Phase 2" ở mục 7. Luật cứng: `CONTEXT.md` mục 3.
Phạm vi được sửa: `backend/app/**`, `backend/tests/**`, `backend/run_simulation.py`. Không đụng `distillation/`, `scripts/`, file .md ở gốc, `pyproject.toml`. Tái dùng schemas, tools, CommentTriage, MockLLMAdapter đã có; không viết lại. Agent khác đang sửa `math_tts_normalizer.py`, `comment_triage.py` và hai file test của chúng: chỉ gọi, không sửa.

## Cần có
1. `core/state_machine.py`: `StreamDirectorFSM` đủ 10 trạng thái + `OUTRO_SUMMARY`; bảng chuyển trạng thái tường minh, chuyển sai thì báo lỗi; PAUSE/RESUME (sau câu hiện tại), SKIP, EMERGENCY_FALLBACK từ mọi trạng thái đang phát và khôi phục về đúng chỗ, INJECT_ANNOUNCEMENT ở điểm nghỉ kế tiếp.
2. `core/audio_choreographer.py`: pre-buffer block N+1 khi đang phát N; đẩy tiếp khi nhận BLOCK_PLAYBACK_FINISHED hoặc quá `duration_ms + 1500ms`; bỏ qua sự kiện FINISHED trùng hoặc của block cũ; TTS lỗi/treo thì phát block fallback dựng sẵn, im lặng không quá 3 giây.
3. `agents/verifier_agent.py` (temperature 0.0, phán quyết chỉ lấy từ SymPy) tách khỏi `agents/tutor_persona_agent.py` (không tự phán đúng sai; chỉ nhận câu hỏi đã sanitize). Không verify được thì vào mentor queue, không đoán.
4. Adapters: chat `base.py`, `mock_sim.py` (120 comment/phút, tỷ lệ 60/20/10/10, có seed); tts `base.py`, `mock_tts.py`. Mọi text tới TTS đi qua normalizer tại một điểm chung. Adapter thật để Phase 4.
5. `enqueue_for_mentor` ghi SQLite `mentor_queue`; `moderation_log`.
6. Hai vòng asyncio chạy song song; SymPy không block event loop; hủy task sạch khi kết thúc.
7. `python backend/run_simulation.py` chạy trọn 2 câu hỏi bằng clock ảo, in log trạng thái và thống kê, dưới 30 giây.

## Test
`test_fsm_transitions.py`, `test_audio_choreographer.py`, `test_agents.py` (gồm người xem ép đáp án sai), `test_simulation_integration.py`. Dùng clock/sleep tiêm vào, không ngủ thật. Vote: mỗi user chỉ tính lượt mới nhất của câu hiện tại.

Nghiệm thu: `python scripts/gate.py` PASS và mô phỏng chạy hết không exception.
