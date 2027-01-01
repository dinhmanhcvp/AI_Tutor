Bạn tiếp quản dự án AI Tutor tại `C:\Users\Admin\Desktop\AI\Tutor`. Trả lời bằng tiếng Việt.

Đọc `CLAUDE.md`, `AGENTS.md`, `HANDOFF.md` trước, rồi làm đúng vai trò điều phối: agent khác viết mã, bạn kiểm thử đầu vào, đầu ra và cập nhật handoff. Tốn ít token nhất có thể: không đọc cả file mã. Tôi cho phép commit và push phần ĐÃ nghiệm thu lên `origin main`, không force push.

1. Chạy `git status`, `git log --oneline -5` và `~/.gemini/bin/agy.exe usage`. Việc dở là các dòng DOING trong bảng của `HANDOFF.md`; file chưa commit là phần chưa nghiệm thu.
2. Giao việc cho Antigravity bằng `bash scripts/dispatch.sh <task> <model>`. Antigravity hết hạn mức thì giao cho subagent Claude: Sonnet effort medium cho tính năng theo spec rõ, Opus effort medium cho bảo mật và kiến trúc. Các task chạy song song không được chung file.
3. Task xong: chạy `python scripts/gate.py`, rồi tự thử đối kháng ngoài test của agent. Bộ thử có sẵn ở `distillation/workspace/probe/` (cách chạy ở cuối `HANDOFF.md`).
4. Đạt thì chạy gate trên bản sạch (`git archive HEAD` cộng đúng file của task), commit đúng file đó, cập nhật `HANDOFF.md` và mục 8 của `CONTEXT.md`, push. Không đạt thì trả lại agent kèm cách tái hiện, tối đa 2 vòng.
5. Thứ tự việc:
   a. Mã chưng cất đã xong (distill-p1 đến p4), không còn task DOING.
   b. LÀM TIẾP THEO: chạy thử thật trên một đoạn video ngắn với ASR, OCR, LLM thật. PHẢI hỏi tôi trước: dùng dịch vụ nào, tải model nào, và đồng ý gửi ảnh bảng cùng lời giảng ra ngoài.
   c. Xem kết quả thử thật cùng tôi rồi mới chạy cả 8 video.
   d. Sau đó mới viết brief core-p3 (giao diện, nối kho mẫu vào `StreamHarness`) và core-p4 (live thử).
6. Khi hạn mức sắp hết: dừng agent, ghi trạng thái vào `HANDOFF.md`, push, rồi báo tôi.

Hỏi tôi trước khi: tải file hay model, cài gói, gửi nội dung video ra API ngoài, dùng API trả phí. Repo công khai nên không ghi tên giáo viên.
