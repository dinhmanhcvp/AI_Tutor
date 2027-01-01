# distill-p3a
Trạng thái: READY_FOR_REVIEW

Đã xong: `distillation/stages/s6_index_export.py`, `distillation/tests/test_index_export.py`.
Đang dở: không.

Quyết định, giả định:
- Stage lấy upstream từ `context.artifacts`: `s1_asr_prosody`, `s4_extract_pedagogy` (segments), `s5_verify_sanitize` (VerifiedAssets). Tên stage 5 là giả định.
- StyleCard trùng = cùng fsm_state, subject, topic_tag, trigger_situation, pedagogical_move (không phân biệt hoa thường). source_count chỉ đếm giáo viên trong lần xuất này.
- WPM range = (P50, P75) của phase_wpm_values (thiếu thì speaking_rate_wpm), không có dữ liệu thì (0, 0). Từ/lượt theo trạng thái là trung bình.
- id giáo viên xuất hiện trong nội dung thì dừng xuất (ExportError).
- Đổi thư mục bằng hai lần rename: có khoảng rất ngắn không có thư mục; lần chạy sau tự khôi phục. Backend đang mở chroma thì lần đổi tên báo lỗi, bản cũ còn nguyên (chưa thử với tiến trình khác giữ khóa).

Test: `PYTHONUTF8=1 python -m pytest distillation/tests/test_index_export.py -q` -> 8 passed, 2.34s.
Sửa thêm: đổi tên thư mục thử lại khi PermissionError (`RENAME_RETRY_DELAYS`, tổng 1,95s, `sleep` tiêm qua `export_assets`); 10 passed.
Việc tiếp theo: CLI gọi `export_assets` cho mọi job DONE, đăng ký `IndexExportStage` trong pipeline. Chưa chạy `scripts/gate.py` (agent khác đang sửa dở).
