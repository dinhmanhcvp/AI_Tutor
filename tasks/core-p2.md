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

## Vòng 2 (người điều phối trả lại 31/12/2026)
Mỗi lỗi thêm một test hồi quy, không viết lại phần khác. Được sửa thêm `comment_triage.py` và test của nó (core-p1-fix đã xong) cho mục 4 và 5.
1. TTS lỗi hoặc treo một lần thì cả block bài giảng bị thay bằng fallback, bước giải mất luôn trên bảng lẫn lời đọc. Với `failure_rate=0.3`, seed 4, chỉ còn 1/6 bước giải. Phải phát fallback trong lúc chờ rồi thử lại TTS cho chính block đó; hết số lần thử thì vẫn hiện `display_text` và `board_actions` của bước lên bảng. Không bước nào được mất, thứ tự giữ nguyên, im lặng vẫn dưới 3 giây.
2. `_VAR_VALUE_RE` cắt số thập phân: "x = 5.0001 cũng đúng mà" thành x = 5, AI trả lời "nhận xét đúng rồi". Phải nhận số thập phân (cả dấu phẩy) đúng giá trị; không đọc được trọn vẹn thì chuyển mentor.
3. Câu lạc đề vẫn bị ghép vào bước giải vì trùng vài từ: "tích phân của e mũ x bình phương là gì ạ" được trả lời bằng bước "Bình phương hai vế". Không khớp chắc chắn thì vào mentor queue, không đoán.
4. `parse_poll_vote` tính phiếu cho câu phủ định hoặc câu hỏi: "em không chọn A đâu, sai rồi", "đáp án A sai phải không thầy" đều thành phiếu A. Phải trả None; "em chọn B", "B ạ", "đáp án C ạ" vẫn là phiếu.
5. `sanitize_username` xóa tên "Long", "Hoàng Long", "Phi Long 2k9". Tên thường phải giữ, từ tục vẫn chặn kể cả khi chèn dấu chấm.
6. Mô phỏng seed 3 có bấm tạm dừng trong COUNTDOWN_POLL báo `max_silence_ms=15050`. Xác định đó là lúc tạm dừng (không được tính là im lặng) hay im lặng thật khi đếm ngược, rồi sửa đúng chỗ.
