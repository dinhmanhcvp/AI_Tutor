# core-p3d-ui

Trạng thái: READY_FOR_REVIEW

## Đã xong (chỉ trong `frontend/`)
- `/stage` (16x9, 9x16, `?demo=1`), `/studio`, `/check`, trang 404 tiếng Việt. Font Be Vietnam Pro qua `next/font/local`, biến `--font-sans`.
- Logic thuần trong `lib/`: `player.ts` (đồng hồ audio, báo xong khối), `stage.ts`, `studio.ts`, `check.ts`, `text.ts` (tách chữ Việt khỏi LaTeX), `protocol.ts`, `socket.ts`, `demo.ts`.
- Nhân vật: Thầy Cò (`components/Stork.tsx`), mỏ mở theo `--mouth`.

## Quyết định
- Audio lỗi, bị chặn hoặc đứng quá 1 giây thì chuyển hẳn khối đó sang đồng hồ thật, tính từ lúc nhận khối để khớp watchdog máy chủ. URL không bắt đầu bằng `/media/` thì không tải.
- Khối gửi lại sau khi nối lại (`elapsed_ms` > 0) không phát lại từ đầu; nếu đã xong thì báo xong thêm một lần trên kết nối mới. Khối có `elapsed_ms` = 0 luôn phát mới.
- Trang stage nhớ bảng trong `sessionStorage` để tải lại nguồn OBS không mất đề và các bước cũ (chỉ khi cùng `session_id`).
- `ERROR` không có mã lệnh, nên studio gán cho nút vừa bấm trong 4 giây; ngoài ra hiện thành thông báo chung. Lý do tiếng Anh của FSM được dịch ở `lib/studio.ts`.
- Nút khẩn cấp bấm một lần là chạy (hoàn tác được bằng "Phát lại"). Bắt đầu, bỏ qua đoạn, bỏ câu hỏi, kết thúc phải bấm hai lần.

## Cần đổi ở backend (chưa sửa)
- Trả lời có/không cho từng lệnh, kèm mã lệnh.
- Gửi trạng thái tạm dừng, chế độ duyệt câu hỏi, giờ bắt đầu, hàng đợi mentor và nhật ký chặn cho studio vào muộn.
- `SKIP_STEP` không báo `/stage` dừng tiếng: tiếng chỉ ngắt khi có khối mới hoặc đổi trạng thái.
- Nhãn `board_highlight_region` cắt cứng 48 ký tự giữa chữ (giao diện đã ẩn nhãn trùng lời chú).
- Lời CTA đọc nguyên `problem_id` ("bẫy câu math9_sqrt_01"); giao diện không hiện câu này nhưng tiếng vẫn đọc.
- Chưa có tệp `/media/tts/fallback_prebuilt.mp3` thì màn chờ im lặng.
- Chưa có tài liệu, đăng ký học thử nên `/check` không có hai nút đó. Người xem bằng điện thoại không tự quét được mã trên màn hình: nên đọc hoặc ghim đường dẫn.

## Giới hạn
- `BACKEND_URL` và `NEXT_PUBLIC_WS_URL` được chốt lúc `npm run build`; đổi thì build lại.
- Mở `/stage` bằng trình duyệt thường phải bấm vào trang một lần mới có tiếng. Chưa thử trong OBS thật, chưa thử giọng đọc thật (mới dùng tệp âm thử), chưa nhìn mỏ cử động theo tiếng, chưa thử trình đọc màn hình. Mục `urgent_wellbeing` mới có test logic, chưa thấy trên màn hình.
- "Đã xem" ở mục thầy cô chỉ ẩn trên trang này, máy chủ không biết.
- `/stage` vào muộn lần đầu (chưa có gì trong `sessionStorage`) không có đề và các bước cũ.

## Lệnh test và kết quả
- `npm run typecheck` đạt; `npm run build` đạt; `npm test` 31/31 đạt.
- Chạy với máy chủ thật, adapter mock, bảng tạm ngoài repo: vào studio (mã sai, đúng), bắt đầu, tắt tiếng, phát lại, bỏ qua, tạm dừng, nói tiếp, kết thúc; QR hiện; `/check` chấm điểm, đề không có, máy chủ tắt giữa chừng. Đã xem 1280x720, 540x960 (stage), 1280 và 768 (studio), 320 và 375 (check).
- `python scripts/gate.py`: PASS.

## Việc tiếp theo
Người điều phối nghiệm thu; thử trong OBS với Edge-TTS.
