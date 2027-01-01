# Handoff: distill-p10-theory-review

## Trạng thái
READY_FOR_REVIEW

## Đã xong
- `distillation/config.py`: thêm thuộc tính `review_dir` (`<workspace_dir>/review`) và khởi tạo trong `ensure_workspace_dirs()`.
- `distillation/schemas/review.py`, `distillation/schemas/extraction.py`, `distillation/schemas/__init__.py`: thêm `PendingTheoryQueue`, `ReviewDecisionRecord`, `ReviewedMisconceptionNode`, `ReviewedTheoryProblem`, `ReviewedTheoryBundle`, hàm băm nội dung `misconception_content_hash` / `problem_content_hash` (bỏ id phụ thuộc job và bộ đếm tần suất), đọc/ghi nguyên tử `decisions.json` (ném `CorruptDecisionsError` khi tệp hỏng), và trường `pending_count` trên `VerifiedAssets`.
- `distillation/stages/s5_verify_sanitize.py`: nâng `GATE_VERSION = 2` (vô hiệu hóa cache Stage 5 cũ); chạy SymPy kiểm tính đúng/sai và giới hạn sandbox trước khi kết luận `trivially true` để phép kiểm sai (`2 == 3`) luôn bị cách ly; tách `verified_citable` và `theory_citable` (loại claim bị giáo viên tự sửa); đưa lỗi sai và bài tập lý thuyết chỉ trượt do "không kiểm được" qua đủ khử danh tính vào `<workspace_dir>/review/<job_id>_pending.json` với `sympy_verified=False` / `verified=False` (ghi nguyên tử, thay mới thành danh sách rỗng khi không còn mục).
- `distillation/stages/s6_index_export.py`: thêm `reviewed_theory.json` vào `MANAGED_NAMES` (cùng cơ chế thay thư mục nguyên tử); chỉ xuất mục `approved` ra `reviewed_theory.json` (`version`, `misconceptions`, `problems`, cờ SymPy `false`, `human_approved: true`), không trộn vào `misconception_graph.json` hay `isomorphic_problems.json`, báo số lượng chưa quyết/đã bỏ, và kiểm `forbidden_terms` + `source_teacher_id`.
- `distillation/cli.py`: thêm lệnh `review-pending --job-id <job>` (hiển thị tiếng Việt dễ đọc, hỏi duyệt/bỏ/để sau/thoát, lưu ngay sau mỗi mục vào `<workspace_dir>/review/decisions.json`, báo lỗi không ghi đè khi tệp quyết định hỏng, thoát không tự duyệt khi thiếu stdin tương tác), cập nhật `status` in thêm số mục chờ duyệt, và nối `export-to-tutor` với hàng chờ + quyết định.
- `distillation/README.md`: bổ sung mục hướng dẫn duyệt nội dung lý thuyết chờ duyệt và cập nhật danh sách lệnh CLI.
- `distillation/tests/test_theory_review.py`: thêm 40 test nghiệm thu cho toàn bộ yêu cầu và trường hợp biên.

## Đang dở
- Không còn.

## Quyết định và giả định
- `MathGate.classify` gọi qua `MathGate.check` (tương thích với monkeypatch của bộ evals), phân 3 mức `verified` / `unverifiable` / `rejected`. Biểu thức không phải phép so sánh chỉ được xếp `unverifiable` khi AST an toàn, không chứa toán tử quan hệ/boolean (`Or`/`Not`), không vượt giới hạn và qua phép thử sandbox không lỗi.
- Khóa quyết định tính trực tiếp từ nội dung mục mỗi lần đọc `<job_id>_pending.json`, đảm bảo hai job cùng nội dung chỉ hỏi một lần và sửa một ký tự sau khi duyệt sẽ phải duyệt lại.
- Khi chưa có mục nào được duyệt (hoặc bản duyệt cũ không còn khớp do sửa nội dung), `reviewed_theory.json` không được ghi ra thư mục đích (và bản cũ nếu có sẽ bị gỡ nguyên tử).

## Lệnh test và kết quả thật
- `python -m pytest distillation/tests/test_theory_review.py -v --durations=5` → `40 passed in 9.76s` (exit code 0).
- `python scripts/gate.py` → `21/21` file test PASS (tổng 736 test; `test_theory_review.py` `40 passed in 7.98s`, `test_sympy_verification_gate.py` `91 passed in 3.52s`, `test_distill_evals.py` `3 passed in 10.06s`, mọi file đều dưới 20s), quét placeholder/secret sạch, `GATE: PASS` (exit code 0).

## Việc tiếp theo
- Người điều phối nghiệm thu và đánh dấu `ACCEPTED` trong `HANDOFF.md`.

## Cập nhật vòng sửa (review)
- Trạng thái: READY_FOR_REVIEW
- cli.py: _is_interactive_stdin chỉ kiểm isatty (bỏ nhánh click/typer.testing); review-pending in thêm dòng 'Lưu ý: SymPy chưa kiểm đáp án này, hãy tự kiểm trước khi duyệt.' cho bài tập.
- test_theory_review.py: invoke_cli tự patch _is_interactive_stdin khi có input; test stdin không tương tác vẫn chạy mã thật; thêm test dòng lưu ý.
- Kết quả: test_theory_review 41 passed; python scripts/gate.py -> GATE: PASS.
