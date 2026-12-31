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

## Vòng 2 (người điều phối trả lại 31/12/2026)
Vòng 1 đã vá đúng và qua phép thử: đổi ROI, artifact cụt, `src_01\n`, chốt nét viết nhỏ cuối video và trước khi đổi trang. KHÔNG làm lại các phần đó. Phép thử nằm ở `distillation/workspace/probe/` (chỉ có trên máy này), chạy với `PYTHONUTF8=1`.
1. Lỗi mới do bản vá: trên clip thật 5 phút (`python distillation/workspace/probe/probe_real.py che 1 0.004 0.006`), keyframe đầu tiên chốt ở giây 52 thay vì giây 2, dù bảng đã đầy chữ từ đầu. Trước bản vá: 2, 72, 145, 172, 194, 204, 268, 281. Sau: 52, 112, 159, 195, 233, 281, 291. Trạng thái ổn định phải được chốt ngay khi đủ 1,5 giây (hai lần cuộn trang ở giây 172 và 204 phải ra keyframe trong khoảng 3 giây), vì Stage 3 ghép mốc này với lời giảng. Tìm nguyên nhân gốc, có thể ở phần phân biệt con trỏ chuột.
2. Chưa có test hồi quy nào cho 5 lỗi vòng 1. Thêm mỗi lỗi một test, và một test cho mục 1 (bảng có sẵn chữ, nét viết và con trỏ nhỏ thay đổi liên tục, keyframe đầu phải ra sớm).
3. Tốc độ hiện khoảng 0,12 giây/khung 1152x720 (gồm giải mã), trước là 0,25. Dưới 0,08 thì tốt, không bắt buộc.
