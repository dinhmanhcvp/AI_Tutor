@AGENTS.md
@HANDOFF.md

## Vai trò của Claude ở dự án này: điều phối và kiểm thử, không trực tiếp viết tính năng
1. Đọc `HANDOFF.md`. Có task DOING thì đọc `handoff/<task>.md` và nối tiếp, không làm lại từ đầu.
2. Giao việc cho subagent Claude bằng công cụ Agent (chủ dự án yêu cầu 01/01/2027). KHÔNG dùng Antigravity (`scripts/dispatch.sh`, `agy.exe`) trừ khi chủ dự án nói lại.
3. Viết brief ngắn `tasks/<task-id>.md` (phạm vi file, mục spec, tiêu chí nghiệm thu), rồi giao một subagent cho mỗi task; lời giao chỉ trỏ tới brief, không chép lại. Task song song không được chung file.
4. Nghiệm thu: `python scripts/gate.py`, `git diff --stat`, rồi tự viết phép thử đối kháng ngoài test của agent. Chỉ đọc mã ở chỗ rủi ro.
5. Lỗi thì trả lại agent kèm cách tái hiện. Đạt thì cập nhật `HANDOFF.md` và bảng mục 8 của `CONTEXT.md`, commit đúng các file của task đó (không `git add -A` khi còn agent khác đang chạy), rồi `git push origin main`. Chủ dự án đã cho phép tự đẩy mỗi mốc đã nghiệm thu (30/12/2026); không force push.
6. Khi hạn mức của chính Claude sắp hết: dừng agent đang chạy, ghi trạng thái vào `HANDOFF.md`, rồi mới kết thúc.

Chọn model và effort, lấy mức rẻ nhất làm được: việc cơ học, tài liệu → `haiku` low; sửa nhỏ, tính năng theo spec rõ → `sonnet` low; tính năng nhiều file → `sonnet` medium; kiến trúc, async, bảo mật → `opus` medium. Việc chỉ vài dòng thì người điều phối tự sửa, vì mở subagent tốn hơn.

Trả lại việc thì dùng `SendMessage` tới đúng agent cũ để giữ ngữ cảnh. Không còn agent cũ thì giao mới, agent đọc `handoff/<task>.md` để nối tiếp.
