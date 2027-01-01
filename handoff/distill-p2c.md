# distill-p2c

Trạng thái: READY_FOR_REVIEW

Đã xong: `distillation/deidentify.py`, `distillation/stages/s5_verify_sanitize.py`, `test_sympy_verification_gate.py`, `test_deid_and_copyright.py`. Không có phần đang dở.

## Quyết định
- Sandbox trả `verified=True` cho biểu thức chưa tính xong (`x - 5`, `Eq(x, 5)`). Cổng chỉ nhận so sánh được chứng minh: `==`, `Eq`, `<`, `<=`, `>`, `>=`, nối bằng `and`. `Or`, `Not`, phương trình có điều kiện đều FAIL. Số thập phân đổi sang phân số chính xác.
- `!=` chỉ nhận khi hai vế là số và lệch nhau rõ. Phản ví dụ phải thay số, ví dụ `sqrt((-3)**2) != -3`.
- `correct_option` so với vế phải của đẳng thức CUỐI trong bước CUỐI; phải khớp và là phương án duy nhất khớp. Phương án bằng lời hoặc đáp số làm tròn thì FAIL.
- `diagnostic_questions` không có lời giải để kiểm, nên bị gỡ khỏi bài và ghi quarantine; phần còn lại của bài vẫn được xét.
- Tên thì thay bằng "giáo viên" ("redacted" nếu chuỗi không có khoảng trắng). SĐT, link, mạng xã hội, giá, mã giảm giá, quảng cáo thì loại cả tài sản. Tên nằm trong công thức thì loại.
- Claim sai đã được đính chính vẫn ghi quarantine ("superseded..."), và tài sản trích dẫn nó vẫn được xét.
- Câu đính chính phải có dấu tiếng Việt; không dấu thì coi như không có.

## Giới hạn
- Cổng không biết `sympy_check` có nói đúng về `latex` hay đề bài không: biểu thức đúng nhưng lạc đề vẫn qua.
- Lời văn tự do (`trap_explanation`, `verified_answer` trong `common_student_questions`) không được kiểm toán, chỉ khử danh tính.
- Chỉ bắt tên có trong `forbidden_terms`. Tên một âm tiết trùng từ thường khi bỏ dấu ("Nam" và "năm") sẽ thay cả từ thường; nên khai tên đầy đủ. Danh sách trống thì có cảnh báo.
- Dãy 10 chữ số bắt đầu bằng 0 bị coi là SĐT. Số dạng `0.333333333` chỉ được giữ khi cạnh toán tử và một toán hạng (`x = 0.333333333`); đứng riêng trong câu thì tài sản bị loại.
- Lời kêu gọi được bắt theo quy tắc động từ + kênh/nhóm/page/link/mã QR, nên đề kiểu "5 bạn tham gia nhóm múa" cũng bị loại.
- Cảnh báo số nguồn tính lúc chạy stage; thêm video sau đó không làm stage chạy lại. Stage 6 nên đếm lại khi xuất.

## Cần người điều phối
- Xuất `VerifySanitizeStage` ở `stages/__init__.py` và đăng ký vào pipeline.
- p2b: bước cuối của mỗi bài phải có dạng `<phép tính> == <đáp số>`, đáp số chính xác, phương án là giá trị.

## Test
- `python -m pytest distillation/tests/test_sympy_verification_gate.py distillation/tests/test_deid_and_copyright.py -q`: 91 + 86 test PASS.
- Thời gian file SymPy: thường 5 đến 10 giây; có một lần 41,5 giây khi các agent khác chạy cùng lúc, chưa tìm nguyên nhân chắc chắn.
- `python scripts/gate.py`: lần cuối PASS. Lần trước đó FAIL ở `test_index_export.py::test_failure_keeps_old_export[chroma]` (WinError 5 khi `os.replace` thư mục trong `s6_index_export.py`); chạy lại thì qua, tức là lỗi chập chờn của p3, ngoài phạm vi p2c.
