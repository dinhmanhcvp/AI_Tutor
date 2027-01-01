# core-p4a-live-adapters
Trạng thái: READY_FOR_REVIEW

## Đã xong
- backend/app/adapters/llm/gemini_llm.py, tts/edge_tts_adapter.py, chat/youtube.py, factory.py (không cần sửa __init__)
- backend/tests/test_live_adapters.py

## Quyết định và giả định
- Giá mặc định 0,25/1,50 USD mỗi triệu token là giả định, chưa đối chiếu bảng giá.
- Phân loại lỗi trả is_safe=False, rejection_reason="llm_unavailable: ...". Timeout và 429 không thử lại; 5xx/lỗi mạng thử lại 1 lần.
- Adapter LLM thay "Bạn <biệt danh>" trong VERIFIED_FACT bằng "Các em".
- factory chặn edge_tts khi ALLOW_EXTERNAL_UPLOAD=false (ngoài yêu cầu brief).
- duration_ms = max(mốc thời gian cuối, số byte / 6 cho mp3 48 kbit/s) để không cắt đuôi âm thanh.
- YouTube: bỏ trang đầu (lịch sử); timestamp_ms lấy từ Clock của harness.

## Lỗ hổng tầng trên (chưa sửa)
1. tutor_persona_agent.answer_question và stream_harness._run_qa_window không bắt lỗi LLM: một GeminiLLMError làm chết director loop, sập buổi live. Cần try/except và câu dự phòng.
2. tutor_persona_agent đưa biệt danh người xem vào VERIFIED_FACT gửi cho LLM (adapter đang vá theo đúng 2 mẫu câu); biệt danh cũng tới Edge-TTS qua câu dự phòng.
3. comment_triage ghi bình luận chưa phân loại được (hết giờ, 429) vào moderation_log như TROLL_OR_INJECTION; cần nhánh riêng cho llm_unavailable.
4. triage_batch gọi LLM tuần tự: mỗi câu tới 6 giây (12 khi 5xx) làm trễ cả phiếu bầu, và không có giữ nhịp gọi.
5. factory.py chưa được nối vào harness/điểm chạy.

## Giới hạn
- Chưa gọi thật Gemini, YouTube, Edge-TTS.
- Cấm tự tính chỉ bằng lời nhắc; không kiểm số mới trong câu trả lời.
- Quota YouTube mặc định chỉ đủ vài giờ ở nhịp 5 giây.
- Cache mp3 không tự dọn.

## Test
`python -m pytest backend/tests/test_live_adapters.py -q` -> 15 passed (0,78 s).
