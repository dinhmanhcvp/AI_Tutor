# core-p3c
Trạng thái: READY_FOR_REVIEW

Đã xong (mục 1-9): adapters/llm/{base,gemini_llm,mock_llm}.py, core/{comment_triage,stream_harness,session_factory}.py,
agents/tutor_persona_agent.py, schemas/ws_events.py, tests/test_llm_budget.py (mới).
Đang dở: không.

Quyết định / giả định:
- Ngân sách: tham số StreamHarness `llm_calls_per_minute=10`, `llm_calls_per_session=200`; phân loại chỉ được 60% phút, 80% buổi.
- Gộp: `classify_batch` (Gemini 10, mock 20, adapter khác 1 mục/lần).
- Luật mới: câu "vì sao/giải thích ... bước N" dựng lại thành câu chuẩn, không phát chữ gốc.
- Lỗi đọc bình luận: báo studio bằng sự kiện ERROR một lần mỗi đợt lỗi.
- Câu trả lời Q&A phát từng block để đọc trạng thái cụm ngay trước khi phát.

Giới hạn:
- Gộp chung một prompt: bình luận độc vẫn có thể tác động nhãn của mục khác ở model thật (chỉ chặn được sai chỉ số); chưa thử Gemini thật.
- Không còn tổng hợp TTS trước cho block Q&A thứ hai.
- Cụm được chuẩn bị nhưng không được chọn vẫn có thể đã vào mentor_queue.

Test thật: `python -m pytest backend/tests -q` → 413 passed. probe_chaos_llm.py → ĐẠT 0. count_llm.py → 23 mục phân loại + 4 lời giảng (trước: 296 + 4); đếm theo lần gọi thật: 19 + 4 = 23.
Không chạy scripts/gate.py (máy đang tải).
