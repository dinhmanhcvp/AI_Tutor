# distill-p13-batch-exclude
Trạng thái: READY_FOR_REVIEW

## Đã xong
distillation/cli.py (`batch`), distillation/tests/test_cli_e2e.py (`test_batch_regions`), distillation/README.md.

## Đang dở
Không.

## Quyết định và giả định
- `exclude` chỉ gồm `;` hoặc khoảng trắng coi như trống (giữ vùng cũ). Vì vậy CSV không xóa được vùng che đã lưu.
- Tên cột gõ sai (ví dụ `excludes`) bị bỏ qua như cột lạ, video chạy không có vùng che mới.

## Lệnh test và kết quả thật
`python -m pytest distillation/tests/test_cli_e2e.py -q`: 5 passed, 4.97 s. Chưa chạy gate.

## Việc tiếp theo
Người điều phối chạy gate và nghiệm thu.
