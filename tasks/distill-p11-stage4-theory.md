# distill-p11-stage4-theory: bài lý thuyết phải đi qua được Stage 4

## Lỗi (đo thật 01/01/2027, sau p9)
- 4/4 bài tập lý thuyết bị loại ở Stage 4: `schema: verified_steps.0.sympy_check`, vì model để phép kiểm rỗng (đúng lời nhắc) còn `VerifiedStep.sympy_check` của backend đòi ít nhất 1 ký tự. Chúng phải sang được Stage 5 để vào hàng chờ duyệt (task p10).
- Bài tính toán đúng bị loại vì phương án dạng `12a` không so được với kết quả 12.
- Cách đọc: 11/13 mục dùng `latex_pattern` không có trong `newly_written_latex`, mục còn lại model tự diễn đạt thay vì theo lời thầy.

## Phạm vi file
- `distillation/stages/s4_extract_pedagogy.py`, `distillation/tests/test_extract_pedagogy.py`, `handoff/distill-p11-stage4-theory.md`
- KHÔNG đụng s5, s6, `cli.py`, `schemas/`, README, backend (agent khác đang sửa hoặc ngoài phạm vi).

## Việc cần làm
1. Bước có `sympy_check` rỗng (hoặc chỉ khoảng trắng): thay bằng hằng có tên, giá trị `theory`, trước khi dựng `PreVerifiedProblem`. Với `MathGate` thật của Stage 5, giá trị này phải cho ra lý do `check is not a comparison`, không bao giờ qua cổng; viết test bằng `MathGate` thật. `problem.verified` vẫn là false.
2. Lời nhắc, sửa ít chữ nhất: (a) bài tính toán phải hỏi một SỐ (ví dụ hỏi tỉ số a2/a1), phương án là số, không chứa chữ cái biến; bài lý thuyết thì để `sympy_check` của bước là chuỗi rỗng; (b) `pronunciations`: `latex_pattern` chép nguyên từ `newly_written_latex` của chunk, `spoken_vi` chép đúng chữ thầy nói trong lời chép, không có thì trả danh sách rỗng.
Các ví dụ trong lời nhắc vẫn phải qua cổng thật (test sẵn có). Không gọi API, không cài gói.

## Nghiệm thu
- Test mới cho ý 1. `python scripts/gate.py` PASS, ghi kết quả thật vào handoff. Test s5/s6/cli đỏ tạm thời do agent khác thì ghi lại, không sửa hộ.
