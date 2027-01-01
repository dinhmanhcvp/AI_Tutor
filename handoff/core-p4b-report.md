# core-p4b-report

Trạng thái: READY_FOR_REVIEW

## Đã xong
`backend/app/core/report_generator.py`, `backend/tests/test_report_generator.py`

## Quyết định và giả định
- `cost` là số hoặc dict, ghi nguyên vào `api_cost` (thiếu thì null).
- `total_votes` là tổng lượt bầu các câu, không phải số người khác nhau (SessionSummary không có).
- Cụm bị SKIPPED không đưa vào báo cáo; bài `verified=False` không vào recap.
- Giới hạn: tên dưới 3 ký tự không bị thay trong văn bản tự do; tên chỉ được nhận ra sau khi sink đã thấy (record_comment hoặc khóa safe_username); tên dạng từ thường sẽ bị thay cả trong lời giảng ghi ở trace. Câu hỏi người xem tự nhắc tên vẫn vào analytics/recap.
- Chưa nối vào StreamHarness / run_simulation (ngoài phạm vi); xuất PDF bằng in từ trình duyệt.

## Test
`python -m pytest backend/tests/test_report_generator.py -q`: 5 passed

## Việc tiếp theo
Nối `record_comment`, `export_session` vào harness.
