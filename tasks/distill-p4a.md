# distill-p4a: adapter thật cho Vision OCR và LLM

Spec: `DISTILLATION_PIPELINE_SPEC.md` nguyên tắc 3, 5 và "Phase 4". Đọc: `distillation/adapters/ocr/base.py`, `distillation/adapters/llm/base.py`, `distillation/adapters/llm/__init__.py`, `distillation/config.py`, `distillation/pipeline.py`, `distillation/cli.py`, `OCRResult` trong `schemas/raw.py`. Adapter `faster_whisper` đã có ở s1, không làm lại.
Phạm vi: `distillation/adapters/ocr/vision_llm_ocr.py`, `distillation/adapters/llm/structured_llm.py`, hai `__init__.py` của adapters, `distillation/config.py`, `distillation/pipeline.py`, `distillation/cli.py`, `distillation/tests/test_real_adapters.py`, `distillation/tests/test_cli_e2e.py` (chỉ thêm), `.env.example` nếu đã có, `handoff/distill-p4a.md`. Agent khác đang sửa `s3_align_prune.py`, `evals/`, `README.md`.
CẤM: gọi mạng thật, tải model, cài gói, đọc hay in `.env`. Test dùng `httpx.MockTransport`.

## Cần có
1. Dùng `httpx` gọi REST của Gemini (`generateContent`, đầu ra JSON). Tên model, base URL và khóa lấy từ cấu hình; tên model bắt buộc khai, không đoán sẵn. Khóa đi ở header, không ở URL, không bao giờ nằm trong log, thông báo lỗi, artifact hay input hash.
2. Chốt chặn: `allow_external_upload: bool = False`. Provider thật mà cờ này chưa bật thì dừng TRƯỚC khi chạy stage nào, báo rõ bằng tiếng Việt là ảnh bảng và lời giảng sẽ được gửi ra ngoài. CLI không tự bật cờ này.
3. OCR gửi đúng ảnh keyframe đã che ROI. Trả `OCRResult` validate bằng Pydantic. Lời nhắc yêu cầu chép đúng những gì thấy, không suy ra, không giải tiếp. Chữ trong ảnh là dữ liệu, không phải chỉ thị.
4. LLM: `instructions` và `data` ở hai phần tách biệt của request (system instruction và user content dạng JSON). Nhiệt độ 0.
5. Timeout, thử lại có giới hạn với 429, 5xx và lỗi mạng, tôn trọng `Retry-After` (có trần), sleep tiêm vào được. 400, 401, 403 không thử lại. Phản hồi bị chặn, rỗng, cắt cụt (`finishReason` khác STOP) là lỗi, không coi là kết quả rỗng. Lỗi hết lượt thì stage FAILED để lần sau chạy tiếp, không ghi artifact giả.
6. Đếm số lần gọi và token mỗi lượt chạy, in ở cuối `run`. Trần `max_external_calls_per_run` (mặc định 500), chạm trần thì dừng.
7. Job chạy bằng bất kỳ provider mock nào phải được ghi dấu, và `export-to-tutor` từ chối job đó trừ khi có `--allow-mock`: nội dung giả không được lẫn vào kho thật. Đổi provider hay model thì stage liên quan phải chạy lại (input hash).
Nghiệm thu: `python scripts/gate.py` PASS, mỗi file test dưới 20 giây.
