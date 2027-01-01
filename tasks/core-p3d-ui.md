# core-p3d: giao diện `/stage`, `/studio`, `/check`

## Phạm vi
Chỉ thư mục `frontend/` và `handoff/core-p3d-ui.md`. Đã cài Next 16 (App Router), React 19, Tailwind 4, KaTeX, TypeScript: KHÔNG cài thêm gói, không tải font. Cần đổi ở backend thì ghi handoff. Spec: `MASTER_ARCHITECTURE.md` mục 5.1 đến 5.3; giao thức: `handoff/core-p3b-ws-hub.md`, `backend/app/schemas/{ws_events,timeline}.py`, tham số từng `board_actions` ở `backend/app/agents/tutor_persona_agent.py`.

## Hướng thiết kế (chủ dự án: dễ dùng, thân thiện, tránh "AI slop")
Ý tưởng chung: **vở ô ly và bút chấm bài**, thứ học sinh Việt Nam nhìn là nhận ra.
- Nền giấy trắng ngà có ô ly rất nhạt. Mực xanh đen cho bài giải, bút đỏ cho chỗ chấm, khoanh, gạch bẫy, bút dạ vàng để tô ý chính. Đáp án đúng được khoanh tay bằng nét SVG, không chỉ đổi màu nền.
- Màu có nhiệm vụ: đỏ là bẫy/sai, xanh lá là đúng. Luôn kèm ký hiệu hoặc chữ, không chỉ dựa vào màu.
- CẤM: gradient tím/xanh, kính mờ, phát sáng neon, thẻ bo tròn to xếp lưới giống hệt nhau, emoji làm icon, chữ quảng cáo rỗng ("Nâng tầm", "Trải nghiệm đỉnh cao"), nhãn in hoa giãn chữ tràn lan, hoạt ảnh trang trí không mang nghĩa, chữ tiếng Anh lộ ra cho người dùng (FSM, telemetry, cluster).
- Font đặt ở MỘT biến CSS `--font-sans`, tạm dùng font hệ thống có đủ dấu tiếng Việt. Dấu tiếng Việt chồng (ế, ộ, ữ) không được bị cắt ở mọi cỡ chữ.
- Tôn trọng `prefers-reduced-motion`. Tương phản chữ đạt AA.

## `/stage` (OBS, `?layout=16x9` 1920x1080 và `?layout=9x16` 1080x1920)
- Khung cố định, co theo cửa sổ, không thanh cuộn, không tường chat. Người xem chủ yếu dùng điện thoại: chữ nhỏ nhất trên khung 16x9 là 30px, 9x16 là 34px; chừa vùng an toàn trên dưới ở 9x16 cho giao diện TikTok/Facebook.
- Các bước giải hiện dần đúng `offset_ms` theo đồng hồ AUDIO, không theo `setTimeout` trôi. Dài quá thì bước cũ thu gọn. Công thức dài tự co, không tràn.
- Nhân vật SVG vẽ riêng, đơn giản, có nét riêng (không phải robot hay mặt cười chung chung): chớp mắt, nhép miệng theo `AnalyserNode`, đủ 5 biểu cảm.
- Biểu đồ bình chọn, thẻ câu hỏi ghim (tối đa 2 dòng), màn CTA kèm `<img src="/api/qr/{problem_id}.png">`, màn chờ kỹ thuật.
- Phát audio liền mạch: gửi `BLOCK_PLAYBACK_FINISHED` đúng một lần khi audio xong. Audio lỗi, trình duyệt chặn tự phát, hay URL giả (`mock://`): dùng đồng hồ `duration_ms` để buổi không kẹt. Vào giữa buổi thì tua theo `elapsed_ms`. `EMERGENCY_FALLBACK` với `mute` ngắt tiếng ngay.
- Mất kết nối: tự nối lại có giãn cách, không hiện lỗi kỹ thuật lên sóng.

## `/studio` (người vận hành không rành kỹ thuật, có thể đang căng thẳng)
- Nhìn 3 giây biết: đang ở đoạn nào, đang nói gì, có gì cần mình xử lý. Nút khẩn cấp luôn ở một chỗ, to, khác hẳn nút khác; các nút không hoàn tác được thì bấm giữ hoặc xác nhận tại chỗ, không dùng `confirm()`.
- Nhập mã studio một lần, giữ trong `sessionStorage`, không bao giờ để trên URL hay log.
- Câu hỏi chờ trả lời (Duyệt, Ưu tiên, Bỏ qua), câu cần thầy cô xem, nhật ký chặn. Mục có lý do `urgent_wellbeing` nổi lên đầu, rõ ràng. Số liệu kỹ thuật (độ trễ, chi phí) gom vào một chỗ phụ, nói bằng lời thường.
- Lệnh bị từ chối phải hiện lý do cạnh nút vừa bấm. Mất kết nối thì báo rõ và khóa nút. Có trạng thái trống có hướng dẫn. Dùng được bằng bàn phím; rộng từ 1024px, không vỡ ở 768px.

## `/check?problem_id=...` (điện thoại, từ 320px)
- Ba câu, mỗi lần một câu, vùng bấm ít nhất 44px, biết đang ở câu mấy, quay lại sửa được. Kết quả nói rõ sai ở đâu bằng giọng động viên, không phán xét. Mất mạng giữa chừng thì giữ câu đã chọn và cho thử lại. Đề không có: màn hướng dẫn, không phải lỗi trắng.
- Nút nhận tài liệu, đăng ký học thử: backend chưa có, nên KHÔNG làm nút giả; ghi vào handoff.

## Kỹ thuật
- TypeScript strict, không `any`. Logic đồng bộ thời gian, xử lý sự kiện tách khỏi component thành hàm thuần trong `frontend/lib/`, test bằng `node --test` (Node 24 chạy thẳng `.ts`).
- Proxy `/api`, `/media` tới `BACKEND_URL` (mặc định `http://127.0.0.1:8000`) bằng rewrites; WebSocket nối thẳng, địa chỉ qua `NEXT_PUBLIC_WS_URL`.
- Chữ từ máy chủ chỉ render dạng text hoặc KaTeX với `trust: false`, `throwOnError: false`. Không `dangerouslySetInnerHTML` ngoài kết quả KaTeX.
- Trang `/stage?demo=1` chạy buổi mẫu ngắn từ dữ liệu trong `frontend/lib/demo.ts` để xem không cần backend, đi qua đúng bộ xử lý sự kiện thật.

## Nghiệm thu
`npm run typecheck`, `npm run build`, `npm test` đều qua. Người điều phối sẽ chụp màn hình cả ba trang ở nhiều cỡ và chạy một buổi với máy chủ thật (adapter giả).
