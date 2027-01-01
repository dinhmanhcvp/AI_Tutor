# core-p4d: giọng đọc VieNeu-TTS (Hải Đăng) chạy tại chỗ

Chủ dự án chọn giọng dựng sẵn "Hải Đăng". Không nhân bản giọng ai.

## Dữ kiện đã đo (máy chủ dự án, CPU i5-12500H, đang bận)
- Gói `vieneu==3.9.2` nằm ở môi trường riêng `distillation/workspace/tts/venv/Scripts/python.exe` (ngoài git). KHÔNG cài vào Python của dự án, KHÔNG import `vieneu` trong backend.
- `Vieneu(backend="onnx", precision="int8")`, `infer(text, voice="Hải Đăng")` trả `np.float32` 48 kHz. Nạp model khoảng 10 giây; RTF int8 khoảng 0,75, tức câu 10 giây mất 7,5 giây. Model đã có trong cache, chạy với `HF_HUB_OFFLINE=1`.
- `TTS_TIMEOUT` của `AudioChoreographer` ngắn hơn nhiều so với thời gian đọc một đoạn dài: xem `_attempt_tts`, `tts_timeout_ms`, prebuffer.

## Phạm vi file
`backend/app/adapters/tts/vieneu_adapter.py` (mới), `backend/scripts/vieneu_worker.py` (mới), `adapters/factory.py`, `config.py`, `core/audio_choreographer.py`, `core/stream_harness.py`, `core/session_manager.py`, `core/session_factory.py`, `main.py`, `schemas/ws_events.py`, `.env.example`, `frontend/app/studio/`, `frontend/lib/studio.ts`, test tương ứng, `handoff/core-p4d-vieneu-tts.md`.

## Việc cần làm
1. Tiến trình con chạy `vieneu_worker.py` bằng `VIENEU_PYTHON`, trao đổi JSON từng dòng UTF-8 qua stdin/stdout (log thư viện đẩy sang stderr). Một tiến trình dùng chung, nạp model một lần, sống qua nhiều buổi. Chết thì tự mở lại có giới hạn số lần; tắt máy chủ thì tiến trình con phải tắt theo, không để lại tiến trình mồ côi. Đường dẫn ghi tệp do adapter tạo, không lấy từ nội dung chat.
2. Cache theo TỪNG CÂU (băm giọng + precision + phiên bản + câu), ghép thành một WAV cho mỗi khối, ghi nguyên tử, `duration_ms` tính từ số mẫu thật. Câu giữ nguyên thì không đọc lại. Cách ngắt câu không được cắt sai số thập phân hay làm mất chữ.
3. Khi người gọi hết giờ hoặc bị hủy, câu đang đọc vẫn đọc xong và vào cache (lần thử lại dùng được). Câu cho khối sắp phát được ưu tiên trước việc đọc sẵn.
4. Đọc sẵn: trước khi phát, mọi lời cố định của các đề đã chọn (mở đầu, đọc đề, chỉ bẫy phần cố định, từng bước, mời làm bài, chuyển câu, chào, câu lấp, câu dự phòng) được tạo vào cache. Lấy lời từ đúng các hàm dựng khối hiện có, không chép lại. `/studio` hiện "Đang chuẩn bị giọng đọc 12/40" và buổi tự bắt đầu khi xong; người điều khiển hủy được. Lần sau cache có sẵn thì vào ngay. Provider khác không đổi hành vi.
5. Lời động (phần trăm bình chọn, trả lời học sinh): không được gây im lặng quá ngưỡng hiện có. Nếu chưa kịp thì dùng câu lấp đã đọc sẵn rồi phát câu trả lời khi xong, không bỏ câu trả lời chỉ vì đọc chậm.
6. `TTS_PROVIDER=vieneu`, `VIENEU_PYTHON`, `VIENEU_VOICE` (mặc định "Hải Đăng"), `VIENEU_PRECISION` (mặc định int8). Thiếu môi trường hay model thì START bị từ chối bằng lời dễ hiểu, không rơi âm thầm về mock. Cache âm thanh có trần dung lượng (ổ C còn khoảng 14 GB), dọn tệp cũ nhất, không dọn tệp của buổi đang chạy.

## Nghiệm thu
- Test bằng worker giả (nhanh, không cần model): worker chết giữa chừng, treo, trả dòng rác, hủy giữa chừng, hai người gọi cùng một câu chỉ đọc một lần, buổi có giọng chậm gấp nhiều lần thời hạn vẫn không im lặng quá ngưỡng và không mất câu trả lời.
- Một lần chạy thật với worker thật: ghi số đo vào handoff (thời gian đọc sẵn một đề, RTF, độ trễ câu trả lời).
- Mọi test cũ, `python -m evals.run_evals`, các probe `probe_p3b.py`, `probe_p3e.py`, `probe_chaos_llm.py` vẫn đạt.
