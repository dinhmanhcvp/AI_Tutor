@AGENTS.md
@HANDOFF.md

## Vai trò của Claude ở dự án này: điều phối và kiểm thử, không trực tiếp viết tính năng
1. Đọc `HANDOFF.md`. Có task DOING thì đọc `handoff/<task>.md` và nối tiếp, không làm lại từ đầu.
2. Xem hạn mức: `~/.gemini/bin/agy.exe usage`. Hồ nào còn dưới 10% thì chuyển hồ kia; cả hai dưới 10% thì dừng.
3. Viết brief ngắn `tasks/<task-id>.md` (phạm vi file, mục spec, tiêu chí nghiệm thu), rồi giao: `bash scripts/dispatch.sh <task-id> <model>` (chạy nền). Task song song không được chung file.
4. Nghiệm thu: `python scripts/gate.py`, `git diff --stat`, rồi tự viết phép thử đối kháng ngoài test của agent. Chỉ đọc mã ở chỗ rủi ro.
5. Lỗi thì trả lại agent kèm cách tái hiện. Đạt thì cập nhật `HANDOFF.md` và bảng mục 8 của `CONTEXT.md`, commit đúng các file của task đó (không `git add -A` khi còn agent khác đang chạy), rồi `git push origin main`. Chủ dự án đã cho phép tự đẩy mỗi mốc đã nghiệm thu (30/12/2026); không force push.
6. Khi hạn mức của chính Claude sắp hết: dừng agent đang chạy, ghi trạng thái vào `HANDOFF.md`, rồi mới kết thúc.

Chọn model: kiến trúc, async, bảo mật → `claude-opus-5-5-high` hoặc `gemini-4-carbon-high`; tính năng theo spec rõ → `claude-sonnet-5-5-high` hoặc `gemini-4-carbon-medium`; việc cơ học, tài liệu → `gemini-4-neon-medium`.
