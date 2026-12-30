Bạn tiếp quản dự án AI Tutor tại `C:\Users\Admin\Desktop\AI\Tutor`. Trả lời bằng tiếng Việt.

Đọc `CLAUDE.md`, `AGENTS.md`, `HANDOFF.md` trước, rồi làm đúng vai trò điều phối: Antigravity (`~/.gemini/bin/agy.exe`) viết mã, bạn kiểm thử đầu vào, đầu ra và cập nhật handoff. Tốn ít token nhất có thể: không đọc cả file mã, không dùng subagent. Tôi cho phép commit và push phần ĐÃ nghiệm thu lên `origin main`, không force push.

1. Chạy `git status` và `~/.gemini/bin/agy.exe usage`. Hồ Gemini 5 giờ có lại lúc 00:13 ngày 31/12/2026. Chưa có thì báo tôi giờ có lại rồi dừng.
2. Nối tiếp bằng `scripts/dispatch.sh` với mã hội thoại trong `HANDOFF.md`, tối đa 2 agent cùng lúc, dùng Gemini, theo thứ tự:
   - `distill-p1` (`gemini-4-carbon-high`): tìm nguyên nhân gốc của `test_1fps_video_sampling_from_higher_fps_mp4`, không sửa số mong đợi cho khớp; thêm test trang đề cuộn lên xuống và test khi máy không có ffprobe.
   - `core-p1-fix` (`gemini-4-carbon-medium`): chỉ còn viết test cho Vòng 2.
   - `core-p2` (`gemini-4-carbon-high`): đã có `stream_harness.py` nhưng chưa ai kiểm tra; còn `run_simulation.py` và 4 file test.
3. Task xong: chạy `python scripts/gate.py`, rồi tự thử đối kháng ngoài test của agent. Với `distill-p1`, cắt 5 phút quanh phút 48 đến 53 của video thử, chạy bước lọc khung hình với OCR giả và xem một ảnh ghép.
4. Đạt thì commit đúng file của task đó, cập nhật `HANDOFF.md` và mục 8 của `CONTEXT.md`, push. Không đạt thì trả lại agent kèm cách tái hiện, tối đa 2 vòng.
5. `distill-p1` đạt thì giao `tasks/distill-p2.md`. Chưa làm core-p3, core-p4: chưng cất phải xong trước.
6. Khi hạn mức của bạn hoặc của Antigravity sắp hết: dừng agent, ghi trạng thái và mã hội thoại vào `HANDOFF.md`, push, rồi báo tôi.

Hỏi tôi trước khi: tải file hay model, cài gói, gửi nội dung video ra API ngoài, dùng API trả phí. Repo công khai nên không ghi tên giáo viên.
