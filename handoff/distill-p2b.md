# distill-p2b: Stage 4, trích xuất sư phạm
Trạng thái: READY_FOR_REVIEW

## Đã xong
- distillation/stages/s4_extract_pedagogy.py
- distillation/adapters/llm/mock_extract.py
- distillation/tests/test_extract_pedagogy.py

## Đang dở
Không.

## Quyết định và giả định
- LLM trả thêm `claims`, `fsm_state`, `topic_tag`; tài sản trỏ tới claim bằng `claim_refs` (chỉ số), mã đổi sang claim_id.
- `problem.verified=False` cho tới Stage 5. Mỗi chunk keep tạo một PedagogicalSegment; `post_question_pause_sec` để None.
- So số liệu bài đẳng cấu với mọi dãy dòng bảng liên tiếp của mọi chunk. Bỏ qua dấu âm (biến thể chỉ đổi dấu bị loại), số mũ 2/3 trên chữ, g=10/9,8, 9.81, 3.14. Số mũ 2/3 trên số (2^{3}) vẫn tính.
- Tài sản trùng: giữ bản đầu; `source_count`, `observed_frequency`, `frequency` luôn là 1.
- `mock_extract` chỉ sinh bài mới cho dòng bảng dạng `ax + b = c`.

- Misconception/problem có claim_ref không trỏ tới claim hợp lệ (không tồn tại hoặc sai schema) thì vào `rejected`; ref tới claim trùng ra id bản đầu.

## Lệnh test và kết quả thật
`PYTHONUTF8=1 python -m pytest distillation/tests/test_extract_pedagogy.py -q` → 14 passed.
Chưa chạy `scripts/gate.py` (p2a, p2c đang viết song song).

## Việc tiếp theo / ngoài phạm vi
- Đăng ký stage vào pipeline; truyền `MockLLMAdapter(HANDLERS)` (gộp HANDLERS của các phần).
- Đề nghị hợp đồng (không bắt buộc): `AlignedChunk` chưa có `problem_statement` của OCR; thêm vào thì so đề gốc chính xác hơn.
- Stage 5 cần khử danh tính cả `segments`, `chunks`, `rejected.payload` (đang là dữ liệu thô).
