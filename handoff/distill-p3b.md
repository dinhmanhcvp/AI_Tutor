# distill-p3b
Trạng thái: READY_FOR_REVIEW

## Đã xong
- `backend/app/tools/distilled_knowledge.py` (mới): `StyleRetriever`, `MisconceptionLookup` (+ `StyleExample`, `MisconceptionHit`).
- `tutor_persona_agent.py`: tham số `style_retriever` tùy chọn; tối đa 2 mẫu, đánh dấu là dữ liệu văn phong, lọc `detect_unsafe_content`; lỗi retriever bị nuốt.
- `verifier_agent.py`: tham số `misconception_lookup` tùy chọn. Gợi ý chỉ nối vào `verified_fact` của nhánh VERIFIED_STEP_EXPLANATION; nhánh cuối (trước đây chuyển mentor) trả VERIFIED_STEP_EXPLANATION từ node đã kiểm chứng. Nhánh chấm đáp án/giá trị (đúng/sai do SymPy) không đụng tới.
- `math_tts_normalizer.py`: `load_distilled_lexicon(path, normalizer=None)`; không tự nạp lúc import.
- `backend/tests/test_distilled_knowledge.py`: 11 test.

## Quyết định
- Backend không import `distillation`; schema khai báo lại cục bộ.
- Từ điển: "không đè quy tắc có sẵn" = bỏ mục mà normalizer gốc đã biến đổi pattern vượt quá việc xóa ký tự LaTeX. Áp dụng qua placeholder để các quy tắc sau không làm hỏng lời đọc; khớp theo ranh giới (không dính `[A-Za-z0-9_\]` hai bên).
- Tra lỗi sai dùng cosine của `embed_text` (ngưỡng 0.5, lexical), sẽ kém với diễn đạt khác từ.
- Nhánh thay mentor: verdict mang `sympy_verified=True` dựa trên node đã kiểm chứng offline, `sympy_expression="misconception_graph"`.
- Test StyleRetriever dùng chromadb giả (chưa thử với kho thật vì `backend/data/distilled/` chưa tồn tại).

## Lệnh test
- `python -m pytest backend/tests -q`: 317 passed.
- `python backend/run_simulation.py`: SIMULATION COMPLETED CLEANLY.
- Chưa chạy `scripts/gate.py`.
