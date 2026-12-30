# distill-p1: Distillation Phase 1 (schemas, checkpoint, tiền xử lý media)

Spec: `DISTILLATION_PIPELINE_SPEC.md` mục 1, 2 (Stage 0, 1, 2), 3, 6.1 và "Phase 1" ở mục 7. Luật cứng: `CONTEXT.md` mục 3.
Phạm vi được sửa: chỉ `distillation/**`. Không đụng `backend/`, `scripts/`, `pyproject.toml`, file .md ở gốc. Các gói cần dùng đã cài (opencv, numpy, pillow, chromadb, faster-whisper, typer, rich); ffmpeg có trong PATH. Không cài thêm gói; SSIM tự tính bằng OpenCV/numpy.

## Cần có
1. `config.py` (pydantic-settings), `schemas/raw.py`, `aligned.py`, `distilled.py` (đúng schema ở mục 3 spec).
2. `state_db.py`: job + trạng thái từng stage (PENDING, DONE, FAILED) và artifact; ghi atomic; job trùng SHA-256 thì dùng lại; resume bỏ qua stage đã DONE, nhưng chạy lại nếu file artifact đã mất.
3. `stages/s0_ingest.py`: hash theo chunk, ffmpeg tách WAV 16 kHz mono PCM16 (gọi bằng list, không shell=True), metadata, chat replay tùy chọn, `source_teacher_id` phải dạng `src_NN`. Video không có âm thanh hay hỏng thì báo lỗi rõ và đánh dấu FAILED.
4. `stages/s1_asr_prosody.py`: abstract ASR + `MockASR`; adapter faster-whisper lazy import, luôn giải phóng model kể cả khi lỗi; tính WPM, khoảng nghỉ sau câu hỏi, số từ mỗi lượt. GPU máy này chỉ 4 GB VRAM (không phải 12 GB): model và compute_type phải cấu hình được. Không tải model trong test.
5. `stages/s2_keyframe_ocr.py`: 1 FPS, ROI + vùng loại trừ, change + stability 1.5 giây, không giữ cả video trong RAM, OCR abstract + `MockOCRAdapter`, tính `newly_written_latex`.
6. Bộ chạy pipeline tối thiểu nối 3 stage và cho phép tiêm stage sau này vào (Phase 2 và 3 sẽ thêm s3 đến s6).

## Test
`test_keyframe_dedup.py` (giảm ít nhất 85%, webcam động không kích hoạt, chỉ chốt khung đã ổn định), `test_checkpoint_resume.py` (đếm số lần gọi ASR/OCR để chứng minh không chạy lại), `test_ingest_asr.py`. Video thử tự sinh, ngắn, trong tmp_path.

Nghiệm thu: `python scripts/gate.py` PASS.
