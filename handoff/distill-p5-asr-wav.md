# distill-p5-asr-wav

Trạng thái: READY_FOR_REVIEW (gate: xem dòng kết quả cuối)

## Đã xong
- `distillation/stages/s1_asr_prosody.py`: thêm `load_wav_float32_mono_16k` (dùng `wave` + numpy). `FasterWhisperASRAdapter.transcribe` đọc WAV trước khi nạp model và truyền mảng float32 mono [-1,1] cho `model.transcribe`, không còn đường dẫn nên faster-whisper không gọi PyAV. WAV không phải PCM16/mono/16 kHz: `ValueError` nêu rõ định dạng nhận được và định dạng cần.
- `distillation/tests/test_ingest_asr.py`: test mới mảng float32 (đúng dtype, số mẫu, giá trị), test từ chối 44,1 kHz và stereo (model không được nạp). Test cũ dùng file WAV giả `b"RIFF_stub"` nên đổi sang WAV thật (`_write_wav`); không nới lỏng assert nào.

## Quyết định
- Đọc WAV trước khi nạp model: lỗi định dạng không tốn nạp model.
- Không cài/đổi gói, không tải model, không đổi mặc định.

## Lệnh test
- `python -m pytest distillation/tests/test_ingest_asr.py -q`: 22 passed in 2.26s
- `python scripts/gate.py`: GATE: PASS (11 file test đều PASS; test_ingest_asr 22 passed)

## Chưa làm
- Chưa chạy Whisper thật (task cấm tải model).
