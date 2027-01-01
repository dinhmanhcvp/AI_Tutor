# Handoff distill-p6-asr-context
Trạng thái: READY_FOR_REVIEW

Đã xong:
- `distillation/stages/s1_asr_prosody.py`: `model.transcribe(..., condition_on_previous_text=False)` cố định, không thêm cấu hình.
- Khóa cache Stage 1 (`hash_stage_inputs`) đã có danh sách tham số adapter; thêm `asr_condition_on_previous_text: False` nên transcript tạo bằng cách cũ không còn khớp khóa, ASR chạy lại.
- `distillation/tests/test_ingest_asr.py`: model giả kiểm tra nhận `condition_on_previous_text=False`.

Lệnh test (kết quả thật):
- `python -m pytest distillation/tests/test_ingest_asr.py distillation/tests/test_checkpoint_resume.py -q`: 27 passed
- `python scripts/gate.py`: GATE PASS

Không chạy model thật, không cài gói.
