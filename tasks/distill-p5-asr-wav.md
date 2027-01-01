# distill-p5-asr-wav: Whisper thật không đọc được WAV

## Lỗi (tái hiện được trên máy này)
`WhisperModel.transcribe(str(path))` ném `TypeError: open() got an unexpected keyword argument 'metadata_errors'`:
faster-whisper 1.2.1 gọi `av.open(..., metadata_errors=...)`, PyAV 19.0.2 đã bỏ tham số này. Mọi lần chạy ASR thật đều chết.

## Phạm vi file
- `distillation/stages/s1_asr_prosody.py` (chỉ adapter faster-whisper)
- `distillation/tests/test_ingest_asr.py`
- `handoff/distill-p5-asr-wav.md`

## Việc cần làm
- Adapter tự đọc WAV bằng `wave` (thư viện chuẩn) và numpy, rồi truyền mảng `float32` mono trong [-1, 1] cho `transcribe`, không để faster-whisper gọi PyAV. Nếu trong file đã có hàm đọc WAV thì dùng lại.
- Stage 0 xuất WAV PCM 16-bit, mono, 16 kHz. WAV khác định dạng đó: báo lỗi rõ ràng, không đọc sai lặng lẽ.
- Không cài, nâng hay hạ gói. Không tải model, không chạy model thật trong test. Không đổi mặc định cấu hình.

## Nghiệm thu
- Test mới, với model giả qua `model_factory`: nhận `numpy.ndarray` float32, đúng số mẫu và đúng giá trị; WAV 44,1 kHz hoặc stereo bị từ chối với thông báo rõ.
- Chạy `python -m pytest distillation/tests/test_ingest_asr.py -q` và `python scripts/gate.py` PASS. Ghi kết quả thật vào handoff.
