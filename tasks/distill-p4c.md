# distill-p4c: lời nhắc Stage 4 khớp với cổng Stage 5

Phạm vi: `distillation/stages/s4_extract_pedagogy.py` (chỉ phần lời nhắc và hash của nó), `distillation/tests/test_extract_pedagogy.py` (chỉ thêm), `handoff/distill-p4c.md`. Đọc `handoff/distill-p2c.md` và phần kiểm biểu thức trong `distillation/stages/s5_verify_sanitize.py`.

Model thật chỉ biết điều viết trong lời nhắc. Hiện lời nhắc chưa nói cú pháp `sympy_check` và các giá trị hợp lệ, nên Stage 5 sẽ loại gần hết.
1. Lời nhắc nêu đủ, ngắn gọn: cấu trúc JSON mong đợi; giá trị hợp lệ của `fsm_state`, `difficulty`, `domain`, `max_words_recommended`; cú pháp `sympy_check` mà cổng nhận (so sánh chứng minh được, số chính xác, hàm được phép); bước cuối của bài dạng `<phép tính> == <đáp số>`; phương án là giá trị và chỉ một phương án khớp; phản ví dụ phải thay số; `claim_refs`; không biết thì để trống, không bịa; không chép đề gốc và lời giáo viên; không ghi tên người, trung tâm. Có một ví dụ Toán và một ví dụ Vật lý tự nghĩ (có đơn vị, ví dụ F = m*a).
2. Giá trị hợp lệ lấy từ schema (`get_args`), không chép tay, để không lệch khi schema đổi.
3. Đổi lời nhắc thì input hash của stage đổi.
4. Test: chính hai ví dụ trong lời nhắc đi qua được Stage 4 rồi Stage 5 thật (sandbox thật) và ra bài `verified=True`, claim được giữ. Lời giảng không lọt vào lời nhắc.
Nghiệm thu: `python scripts/gate.py` PASS (file của agent khác đang viết dở thì ghi rõ).
