# AI Livestream Tutor

Gia sư AI phát trực tiếp: chữa đề, bắt bẫy đề thi, bình chọn và trả lời bình luận. Trạng thái dự án ở `HANDOFF.md`.

## Chạy thử trong 5 phút

Cài một lần (cần Python 3.12 và Node):

```powershell
npm install --prefix frontend
```

Mỗi lần dùng:

```powershell
python scripts/live.py
```

Lệnh này mở máy chủ và giao diện, rồi in địa chỉ cùng mã studio. Mặc định bình luận và AI là giả, không gửi gì ra ngoài.
Muốn mã studio cố định thì đặt `STUDIO_TOKEN` trong `.env`.

## Đưa vào OBS

1. Trong OBS: **Sources → + → Browser**.
2. URL `http://localhost:3000/stage?layout=16x9`, Width 1920, Height 1080. Phát dọc thì dùng `layout=9x16`, 1080 x 1920.
3. Tích **Control audio via OBS** để tiếng thầy vào buổi phát. Muốn tự nghe: Audio Mixer → bánh răng → Advanced Audio Properties → **Monitor and Output**.
4. Để trống hai ô **Shutdown source when not visible** và **Refresh browser when scene becomes active**.
5. Mở `http://localhost:3000/studio`, nhập mã, chọn câu, bấm **Bắt đầu buổi phát** hai lần.

Chỉ mở một trang sân khấu có tiếng. Mở thêm bằng trình duyệt thường thì tiếng sẽ bị nghe hai lần.

Với giọng VieNeu-TTS, lần đầu dùng một câu phải đọc sẵn 1 đến 2 phút; các lần sau gần như vào ngay.

## Trước khi phát thật

- `CHAT_PROVIDER=youtube` cần `YOUTUBE_API_KEY` và `YOUTUBE_BROADCAST_ID`.
- `LLM_PROVIDER=gemini` cần `GEMINI_API_KEY` và `ALLOW_EXTERNAL_UPLOAD=true`: nội dung bình luận sẽ gửi tới Google.
- `PUBLIC_WEB_URL` phải là địa chỉ điện thoại học sinh mở được, nếu không thì mã QR không dùng được.
- Có chuyện bất thường: bấm **Tắt tiếng khẩn cấp** ở `/studio`. Mất kết nối studio thì ẩn nguồn Browser trong OBS.

## Kiểm tra mã

```powershell
python scripts/gate.py
```

Chưng cất video bài giảng: `distillation/README.md`.
