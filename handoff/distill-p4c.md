# distill-p4c: lời nhắc Stage 4 khớp cổng Stage 5
Trạng thái: READY_FOR_REVIEW

## Đã xong
- `distillation/stages/s4_extract_pedagogy.py`: lời nhắc mới (giá trị hợp lệ lấy từ schema, cú pháp sympy_check, ví dụ Toán và Vật lý `EXAMPLES`). Hash stage đã gồm lời nhắc nên tự đổi.
- `distillation/tests/test_extract_pedagogy.py`: thêm 2 test.

## Quyết định
- Danh sách hàm sympy_check trong lời nhắc là tập con chép tay của whitelist sandbox; ví dụ đi qua cổng thật trong test.

## Lệnh test và kết quả thật
- `python -m pytest distillation/tests/test_extract_pedagogy.py -q` → 16 passed.
- `python scripts/gate.py` → PASS.

## Chưa làm
Chưa thử với LLM thật (không được gọi mạng).
