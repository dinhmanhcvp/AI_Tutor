# core-p4a: adapter thật cho chat, LLM, TTS

## Phạm vi file (chỉ tệp mới, trừ các `__init__.py` của adapters)
`backend/app/adapters/llm/gemini_llm.py`, `adapters/tts/edge_tts_adapter.py`, `adapters/chat/youtube.py`, `adapters/factory.py`, các `__init__.py` trong `adapters/`, `backend/tests/test_live_adapters.py`, `handoff/core-p4a-live-adapters.md`. Chỉ đọc `config.py`, các `base.py`, `distillation/adapters/llm/structured_llm.py` (mẫu HTTP tốt, nhưng backend KHÔNG được import `distillation`).

## Việc cần làm
- **Gemini LLM** (`BaseLLMAdapter`): httpx async, JSON có `responseSchema`, khóa chỉ ở header, không bao giờ trong URL, log hay thông báo lỗi. Timeout ngắn (mặc định 6 giây, không thử lại quá 1 lần): đây là phát trực tiếp. Hết giờ, 429, JSON sai: phân loại bình luận phải rơi về mặc định AN TOÀN (không tự đánh dấu an toàn cho thứ chưa phân loại được); sinh lời giảng thì ném lỗi rõ ràng để tầng trên dùng câu dự phòng. Kiểm xem tầng trên (`tutor_persona_agent.answer_question`, `triage_comment`) xử lý lỗi đó thế nào, thiếu thì ghi vào handoff, không sửa hộ.
- Từ chối chạy khi `allow_external_upload` là false. Không gửi tên hay id người xem. Bình luận nằm trong phần dữ liệu có phân ranh rõ ràng, tách khỏi chỉ dẫn hệ thống. Lời nhắc sinh lời giảng cấm model tự tính: chỉ diễn đạt lại `verified_fact` được đưa vào.
- Chi phí lấy từ số token thật trong phản hồi.
- **Edge-TTS** (gói `edge-tts` đã cài): ghi mp3 vào `media_tts_dir`, `audio_url` dạng `/media/tts/<tên>.mp3`. Tên tệp là băm của giọng + lời đọc (có cache, không dùng `block_id` thô làm đường dẫn). Ghi tệp nguyên tử. `duration_ms` lấy từ mốc thời gian của luồng, không đoán theo độ dài chữ. Có timeout; luồng rỗng là lỗi.
- **YouTube chat**: httpx, Live Chat API v3: lấy `liveChatId` từ `youtube_broadcast_id`, rồi vòng lặp nền tôn trọng `pollingIntervalMillis`, nối `nextPageToken`, khử trùng theo id, hàng đợi có giới hạn (đầy thì bỏ cái cũ nhất và đếm). Bỏ qua lịch sử chat trước khi bắt đầu. Hết quota hoặc live kết thúc: dừng êm, không làm sập buổi phát. API v3 chỉ nhận khóa qua tham số URL hoặc header `X-goog-api-key`: dùng header.
- **`factory.py`**: dựng adapter theo `settings.*_provider`. `facebook`, `elevenlabs`, `openai` chưa làm: báo lỗi nói rõ, không rơi về mock.

## Nghiệm thu
Test chỉ dùng `httpx.MockTransport` và luồng edge-tts giả; không gọi mạng, không `sleep` thật. Test lộ khóa: lỗi, log, repr, URL. `python -m pytest backend/tests/test_live_adapters.py -q` PASS.
