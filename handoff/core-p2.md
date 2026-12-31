# core-p2 handoff

Trạng thái: READY_FOR_REVIEW

## Đã xong
- Đầy đủ mã và kiểm thử Phase 2 (Vòng 1 + toàn bộ 6 bản vá & test hồi quy Vòng 2):
  1. **TTS retry + không mất bước giải** (`backend/app/core/audio_choreographer.py`, test ở `test_audio_choreographer.py` & `test_simulation_integration.py`): Khi TTS lỗi/treo, phát ngay block chờ `SAFE_FALLBACK` (< 3s) song song thử lại TTS cho chính block đó (`max_tts_attempts=3`); hết lượt thử vẫn đẩy block bài giảng giữ nguyên `display_text` và `board_actions` theo đúng thứ tự (6/6 bước với `failure_rate=0.3, seed=4`).
  2. **Số thập phân trong khẳng định nghiệm** (`backend/app/agents/verifier_agent.py`, test ở `test_agents.py`): Đọc trọn vẹn số thập phân dấu chấm/phẩy (`5.0001`, `5,0001`) sang `Fraction` chính xác khi kiểm chứng SymPy; biểu thức vế phải không đọc được trọn vẹn thì đẩy thẳng vào `mentor_queue`.
  3. **Chặn ghép nhầm câu lạc đề vào bước giải** (`backend/app/agents/verifier_agent.py`, test ở `test_agents.py`): Bổ sung bộ chặn chủ đề ngoài bài đang chữa (`_FOREIGN_TOPIC_PATTERNS`) và siết ngưỡng khớp bước giải để không ghép nhầm do trùng từ chung như `"bình phương"`.
  4. **Lọc phủ định/câu hỏi ở `parse_poll_vote`** (`backend/app/core/comment_triage.py`, test ở `test_problem_bank_and_triage.py`): Trả `None` cho câu phủ định hoặc câu hỏi (`"em không chọn A đâu, sai rồi"`, `"đáp án A sai phải không thầy"`), giữ nguyên các mẫu chọn phiếu hợp lệ (`"em chọn B"`, `"B ạ"`, `"đáp án C ạ"`, `"D??"`).
  5. **Giữ tên thường `"Long"`, chặn từ tục chèn chấm** (`backend/app/core/comment_triage.py`, test ở `test_prompt_injection_shield.py`): Giữ `"Long"`, `"Hoàng Long"`, `"Phi Long 2k9"`; chặn từ tục có dấu, không dấu, leetspeak và chèn dấu chấm (`l.o.n`, `l.ồ.n`, `c.a.c`, `d.i.t`...).
  6. **Chẩn đoán & sửa `max_silence_ms=15050` trong `COUNTDOWN_POLL`** (`backend/app/core/stream_harness.py`, test ở `test_fsm_transitions.py`): Nguyên nhân là các nhịp đếm ngược im lặng có chủ đích trong `COUNTDOWN_POLL` (15_000ms) chưa cập nhật `silence_anchor` trước `_handle_break_point()` (cộng 50ms TTS latency = 15_050ms), đồng thời `pause()` lúc đếm ngược chưa đánh thức `_poll_wake_event` ngay. Đã tách cả thời gian `PAUSE` và nhịp đếm ngược có chủ đích khỏi dead-air silence.

## Đang dở
- Không còn.

## Quyết định và giả định
- Chỉ sửa trong phạm vi `backend/app/**`, `backend/tests/**`, `backend/run_simulation.py` và `handoff/core-p2.md`; không chạm `distillation/`.

## Lệnh test và kết quả thật
- `python backend/run_simulation.py` → PASS: 2/2 bài toán hoàn tất trong `1.462s` (`494.4s` ảo, 988 comment, `max_silence=120ms`, `dead_air=0ms`, `mentor_queue=98`, `moderation_log=99`).
- `python -m pytest backend/tests -q -p no:cacheprovider` → PASS: `304 passed in 10.85s`.
- `python scripts/gate.py` → `GATE: PASS` (11/11 file test PASS, quét placeholder/secret sạch).

## Việc tiếp theo
- Người điều phối nghiệm thu Vòng 2 của `core-p2`.
