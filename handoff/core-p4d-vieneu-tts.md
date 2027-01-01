# core-p4d-vieneu-tts

Trạng thái: READY_FOR_REVIEW

## Đã xong (mục 1 đến 6)
Mới: `backend/app/adapters/tts/vieneu_adapter.py`, `backend/scripts/vieneu_worker.py`, `backend/tests/{test_vieneu_tts,fake_vieneu_worker}.py`.
Sửa: `adapters/factory.py`, `config.py`, `core/{audio_choreographer,stream_harness,session_manager}.py`, `main.py`, `schemas/ws_events.py`, `.env.example`, `frontend/lib/studio.ts` và test, `frontend/app/studio/Studio.tsx`.

## Giao thức
- `VOICE_PREPARING` (chỉ studio): `{active: true, done, total}` (total 0 là đang nạp model), rồi `{active: false, reason}`; `reason` khác rỗng là bị từ chối.
- `STUDIO_SNAPSHOT.preparing`: `{done, total}` hoặc null. Hủy bằng `END_SESSION`; lệnh khác lúc này bị từ chối. Hủy hay hỏng thì không có `SESSION_ENDED`, không có báo cáo.

## Quyết định
- Một luồng riêng giữ tiến trình con (không phụ thuộc loại event loop). Câu quá 20 giây + 0,3 giây/ký tự thì giết và đọc lại; mỗi câu thử 2 lần, chết 3 lần liền thì thôi, START sau thử lại.
- Model được nạp ngay khi máy chủ bật. Thiếu `VIENEU_PYTHON`: START bị từ chối tức thì. Thiếu gói, model hay giọng: biết sau khi nạp thử, báo qua `VOICE_PREPARING.reason`, `COMMAND_RESULT` của START đã là ok.
- Câu cố định: dựng lời từ các hàm dựng khối với hai kết quả bình chọn khác nhau, câu nào giống nhau ở cả hai là cố định.
- `choreographer.fillers` có câu lấp thì mới bật chế độ chờ: một lần đọc tới 150 giây, chèn câu lấp mỗi khi im gần 3 giây. Các provider khác không có nên giữ nguyên. Câu lấp mới viết ở `FILLER_LINES`, nên nghe duyệt.
- Câu trả lời soạn trước trong lúc giảng cũng được đọc sẵn. Màn tắt tiếng khẩn cấp vẫn im lặng.
- Cache ở `media/tts/vieneu/`, trần 1 GB (khoảng 3 giờ tiếng), xóa tệp lâu không dùng nhất, chừa tệp của buổi đang chạy. Log worker ở `media/vieneu_worker.log`, ngoài thư mục công khai.

## Số đo thật (Hải Đăng, int8, máy đang chạy việc khác, 1 đề, bình chọn 30 giây)
- Lần đầu: nạp model 5,9 giây, đọc sẵn 24 câu xong ở giây 78,7 (107,7 giây tiếng, RTF 0,67). Buổi thứ hai, model còn nạp: 1,6 giây. Bật lại máy chủ rồi START ngay: 5,5 giây.
- Cả buổi: im lặng dài nhất 2,78 giây, không có đoạn chết, 4/4 câu được trả lời. Hai câu ở phần hỏi đáp phát sau 15 và 31 ms; câu chen giữa bài mất 4,7 giây để đọc (có một câu lấp phía trước); công bố bình chọn 5,3 giây.
- Giết máy chủ lúc đang nạp, lúc đang phát, và Ctrl+Break: không còn tiến trình worker.

## Giới hạn
- Câu chen giữa bài, công bố bình chọn và lời chào cuối thường có một câu lấp đứng trước.
- Chưa nghe bằng tai, chưa mở giao diện chuẩn bị trên trình duyệt. Model đọc ngẫu nhiên: câu đọc hỏng sẽ nằm lại trong cache đến khi xóa tệp.
- Một buổi tự nó vượt 1 GB thì cache vẫn vượt trần.

## Test
- `pytest backend/tests`: 509 passed. `test_vieneu_tts.py`: 18 passed, khoảng 16 giây, lặp 3 lần đạt. `run_evals`: 4 chỉ số PASS.
- `npm run typecheck`, `npm run build` đạt; `npm test` 36/36. `probe_p3b`, `probe_p3e`, `probe_chaos_llm`: ĐẠT 0. Chưa chạy `gate.py` (theo lời giao).
