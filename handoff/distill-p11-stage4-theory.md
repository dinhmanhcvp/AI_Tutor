# distill-p11-stage4-theory
Trạng thái: READY_FOR_REVIEW

Đã xong: `distillation/stages/s4_extract_pedagogy.py` (hằng `THEORY_CHECK = "theory"` thay sympy_check rỗng/khoảng trắng của bước trước khi dựng `PreVerifiedProblem`; `verified` vẫn false). Lời nhắc: bài tính hỏi một SỐ, phương án là số không chứa chữ biến, bài lý thuyết để check rỗng; `latex_pattern` chép nguyên từ `newly_written_latex`, `spoken_vi` chép đúng lời thầy, không có thì trả danh sách rỗng.
Test mới: `test_theory_problem_step_gets_named_constant_and_never_passes_real_gate` (MathGate thật).
Quyết định: MathGate trả "unparseable sympy_check: check is not a comparison" nên test dùng `endswith`.
Kết quả thật: `python scripts/gate.py` GATE: PASS; test_extract_pedagogy 29 passed.
Chưa làm: chưa thử lại với model thật (không gọi API).

## Vòng sửa (nghiệm thu lần 1 chưa đạt)
- `sympy_check` null coi như rỗng (thành `theory`); kiểu khác chuỗi (5, ["x"]) bị loại riêng bài đó bằng lý do `schema: verified_steps...` (validator `_Problem._check_is_text`); các mục khác trong chunk giữ nguyên.
- Test mới `test_non_string_step_check_never_crashes_stage4` (3 ca). Đã bỏ BOM và dòng trống thừa cuối file test.
- `pytest test_extract_pedagogy.py`: 32 passed.
- `python scripts/gate.py`: FAIL, nhưng không thuộc phạm vi: test_sympy_verification_gate (3 ca `x*1 == x`, `0*x == 0` nay qua cổng: s5 đang bị agent khác sửa), test_distill_evals (hệ quả tương tự), test_checkpoint_resume (PermissionError WinError 5, môi trường). Không sửa hộ. Trước vòng này gate PASS.
