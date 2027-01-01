# distill-p6-asr-context: Whisper bịa lặp câu trước

## Lỗi (đo thật, model medium, CPU, 30 giây bài giảng)
Với mặc định `condition_on_previous_text=True`, câu cuối bị thay bằng bản lặp của câu trước. Đặt `False` thì câu đúng trở lại; một đoạn 60 giây khác gần như không đổi.

## Phạm vi file
- `distillation/stages/s1_asr_prosody.py` (chỉ adapter faster-whisper và phần khóa cache ASR nếu cần)
- `distillation/tests/test_ingest_asr.py`
- `handoff/distill-p6-asr-context.md`

## Việc cần làm
- Truyền cố định `condition_on_previous_text=False` vào `transcribe`. Không thêm cấu hình mới.
- Kiểm tra checkpoint/cache Stage 1: transcript tạo bằng cách cũ không được dùng lại lặng lẽ. Nếu khóa cache đã có chỗ ghi phiên bản hay tham số adapter thì thêm vào đó; nếu không có thì ghi rõ vào handoff.
- Không cài gói, không tải model, không chạy model thật trong test.

## Nghiệm thu
- Test kiểm tra model giả nhận `condition_on_previous_text=False`.
- `python -m pytest distillation/tests/test_ingest_asr.py distillation/tests/test_checkpoint_resume.py -q` và `python scripts/gate.py` PASS, ghi kết quả thật vào handoff.
