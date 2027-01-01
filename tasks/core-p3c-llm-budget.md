# core-p3c: giảm số lần gọi LLM trong buổi live

## Đo thật (01/01/2027)
`python distillation/workspace/probe/real/count_llm.py`: buổi mô phỏng 8 phút, 988 bình luận gọi LLM 300 lần: 296 lần phân loại, 4 lần sinh lời giảng. Hạn mức Gemini miễn phí là 15 lần/phút, 500 lần/ngày, nên không chịu nổi một buổi.

## Phạm vi file
`backend/app/core/comment_triage.py`, `agents/tutor_persona_agent.py`, `adapters/llm/` (`base.py`, `gemini_llm.py`, `mock_llm.py`), test tương ứng, `handoff/core-p3c-llm-budget.md`. Làm SAU khi core-p3a được nghiệm thu.

## Việc cần làm
1. Luật tại chỗ quyết được thì không gọi LLM (phiếu, troll, hỏi đáp án, hỏi về bước, trùng cụm đã có).
2. Trùng ý với câu đã phân loại (sau chuẩn hóa) thì dùng lại kết quả; cache có giới hạn. Không dùng lại kết quả "không an toàn vì LLM hỏng".
3. Phần còn lại gộp: một lần gọi cho nhiều bình luận, mỗi mục có chỉ số; thiếu, thừa hay trùng chỉ số thì mục đó coi như chưa phân loại. Một bình luận độc không làm đổi nhãn bình luận khác.
4. Ngân sách: `llm_calls_per_minute` (mặc định 10) và trần mỗi buổi. Lời giảng được giữ phần ưu tiên. Hết ngân sách: câu chưa phân loại vào mentor_queue, buổi phát chạy tiếp bằng lời dựng sẵn.
5. Câu trả lời cho cùng cụm, cùng `verified_fact` thì dùng lại.

## Nghiệm thu
Buổi mô phỏng còn dưới 30 lần gọi, số câu được trả lời và số troll bị chặn không giảm. Test sẵn có không nới.
