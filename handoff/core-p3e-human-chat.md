# core-p3e: AI đáp bình luận như người thật
Trạng thái: READY_FOR_REVIEW

## Đã xong
- `core/chat_host.py` (mới): nhận loại xã giao và dấu hiệu tự hại bằng luật, nhịp, mẫu câu, sổ kết cục.
- `core/stream_harness.py`: liếc chat giữa hai khối và trong đếm ngược; ghi sổ cả cửa sổ hỏi đáp; 4 bộ đếm trong `SessionSummary`.
- `core/comment_triage.py`: tự hại -> đầu `mentor_queue` (`urgent_wellbeing`); xã giao; khẳng định đáp án thành câu hỏi để chấm.
- `agents/tutor_persona_agent.py`: `build_chat_block`; bỏ mã đề khỏi lời nói và prompt; chặn hùa theo.
- `schemas/comment.py`: `social_kind`. `tests/test_chat_host.py` (mới).
- `core/session_factory.py` không cần sửa.

## Kết quả thật
- backend/tests: 479 passed. evals: 15/15, thoát 0.
- probe_chaos_llm ĐẠT 0; probe_p3b ĐẠT 0; count_llm 25 lần gọi; probe_core_p2 qa 0 FAIL (chạy qua wrapper vì script thiếu import). Không chạy gate.py.

## Quyết định và giả định
- Câu trả lời giữa bài không gọi LLM; dài quá 220 ký tự thì chỉ nói `key_point` đã kiểm chứng.
- Không liếc chat trong cửa sổ hỏi đáp.
- Trước khi khóa bình chọn chỉ nói câu giữ đáp án; câu hỏi vẫn được chấm ở cửa sổ hỏi đáp.

## Giới hạn / việc tiếp theo
- `core/session_manager.py` (ngoài phạm vi): tổng kết dở dang chưa mang 4 bộ đếm chat (ra 0).
- Nhận loại bằng luật nên câu diễn đạt lạ sẽ bị bỏ qua hoặc sang LLM.
- Chưa nghe thử giọng TTS thật; thời lượng dưới 12 giây đo bằng TTS giả.
