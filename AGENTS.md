# Luật cho mọi AI agent (Claude, Antigravity/Gemini, Codex...)

Đọc theo thứ tự: `HANDOFF.md` → file brief trong `tasks/` được giao → đúng mục spec mà brief chỉ ra.
Spec: `CONTEXT.md` (luật cứng mục 3), `MASTER_ARCHITECTURE.md` (backend, frontend), `DISTILLATION_PIPELINE_SPEC.md`.

## Khi làm việc
- Chỉ sửa file nằm trong phạm vi brief. Cần sửa ngoài phạm vi thì ghi vào file handoff, không tự sửa.
- Không xóa, nới lỏng hay skip test để cho pass. Test sai thì ghi lý do vào handoff.
- Không để `pass` rỗng, `TODO`, hàm giả, kết quả hard-code cho khớp test. Phần nào chưa làm được phải nói rõ.
- Không ghi API key vào mã. Không gọi API trả phí trong test. Không cài gói mới nếu brief không cho phép.
- Không `git commit`, `git push`, `git reset`, `git checkout`, `git add`. Không đụng file ngoài thư mục dự án.
- Test phải nhanh: không `sleep` thật, dùng clock tiêm vào được. Đích: mỗi file test dưới 20 giây.

## Handoff (bắt buộc)
- Mỗi task có một file `handoff/<task-id>.md`, chỉ agent làm task đó ghi. Tạo ngay khi bắt đầu, cập nhật SAU MỖI file hoàn thành, để bị ngắt giữa chừng vẫn nối tiếp được.
- Nội dung ngắn: Trạng thái (DOING | READY_FOR_REVIEW | BLOCKED), Đã xong (file), Đang dở, Quyết định và giả định, Lệnh test và kết quả thật, Việc tiếp theo.
- Agent chỉ được đặt READY_FOR_REVIEW. Chỉ người điều phối đánh dấu ACCEPTED, sau khi tự kiểm thử, trong `HANDOFF.md`.

## Cổng chất lượng
`python scripts/gate.py` phải PASS (chạy song song mọi file test và quét placeholder/secret).
