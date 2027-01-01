# core-p4b: báo cáo cuối buổi

## Phạm vi file (chỉ tệp mới)
`backend/app/core/report_generator.py`, `backend/tests/test_report_generator.py`, `handoff/core-p4b-report.md`. Chỉ đọc `stream_harness.py` (`SessionSummary`), `adapters/stage/base.py`, `schemas/`.

## Việc cần làm (mục 5.4 của `MASTER_ARCHITECTURE.md`)
- `RecordingStageSink(inner, trace_path, clock)`: bọc một `BaseStageSink`, chuyển tiếp mọi lời gọi và callback, đồng thời ghi từng sự kiện thành một dòng `trace.jsonl`. Lỗi ghi đĩa không được làm dừng buổi phát. Có hàm ghi thêm bình luận thô và kết quả lọc; tên và id người xem phải băm có muối theo phiên, không ghi nguyên văn tên.
- `export_session(summary, problems, clusters, out_dir, cost)` ghi vào `exports/session_<id>/`: `analytics.json` (số người bầu, tỷ lệ mắc bẫy từng câu, cụm câu hỏi nhiều nhất, dead-air, chi phí) và `recap_lead_magnet.md` + `.html` (đề, lời giải đã kiểm, mục "Cảnh báo bẫy thi" theo tỷ lệ thật). Không ai bầu thì ghi "chưa có dữ liệu", không ghi 0%.
- HTML: thoát ký tự mọi nội dung, kể cả câu hỏi người xem; in đẹp bằng CSS `@media print`; không nạp tài nguyên ngoài; công thức để nguyên LaTeX trong thẻ có class `math`. Ghi tệp nguyên tử. `session_id` không được thoát ra ngoài thư mục xuất.

## Nghiệm thu
Test cho từng ý trên, gồm câu hỏi chứa `<script>`, `session_id` là `../x`, buổi không có phiếu. Không thêm gói. `python -m pytest backend/tests/test_report_generator.py -q` PASS.
