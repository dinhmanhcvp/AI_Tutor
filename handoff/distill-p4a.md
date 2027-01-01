# distill-p4a handoff

Trạng thái: READY_FOR_REVIEW

## Đã xong
- `distillation/adapters/llm/structured_llm.py` (mới): `GeminiClient` (httpx, retry, Retry-After trần 60 s, trần số lần gọi, đếm token), `GeminiLLMAdapter`, `ProviderError`.
- `distillation/adapters/ocr/vision_llm_ocr.py` (mới): `VisionLLMOCRAdapter`.
- Hai `__init__.py`, `config.py`, `pipeline.py`, `cli.py` (`--allow-mock`, in số lần gọi/token), `.env.example`.
- `tests/test_real_adapters.py` (mới). `tests/test_cli_e2e.py`: thêm assert từ chối job mock, và thêm `--allow-mock` vào 2 lệnh export cũ (bắt buộc theo yêu cầu 7).

## Đang dở
Không.

## Quyết định và giả định
- Provider: `LLM_PROVIDER=gemini`, `OCR_PROVIDER=vision_llm`; model `LLM_MODEL`, `VISION_OCR_MODEL`; khóa `LLM_API_KEY`, `VISION_OCR_API_KEY` (không tự lấy `GEMINI_API_KEY`).
- `GEMINI_BASE_URL` có mặc định chính thức, bắt buộc https (trừ localhost).
- s3 (ngoài phạm vi) nuốt mọi exception: pipeline kiểm tra `usage.failure` sau mỗi stage, bỏ artifact và đánh FAILED.
- Hash của s2, s3 không chứa tên model: pipeline cộng thêm salt (`hash_salts`).
- Trần gọi tính cả lần thử lại, dùng chung cho cả lô `batch`.
- Job không có `artifacts/<job>/mock_providers.json` (chạy trước bản này) cũng bị từ chối export nếu thiếu `--allow-mock`.

## Lệnh test và kết quả thật
- `python scripts/gate.py`: GATE: PASS (test_real_adapters 19 passed 4,5 s; test_cli_e2e 4 passed 4,9 s).

## Việc tiếp theo / giới hạn
- Chưa gọi Gemini thật lần nào: định dạng request/response mới được kiểm bằng MockTransport.
- Prompt s4 (ngoài phạm vi) không mô tả cú pháp `sympy_check`, kiểu giá trị của `fsm_state`, `difficulty`: model thật có thể bị loại/cách ly nhiều. Nên thử 1 đoạn ngắn trước khi chạy cả video.
- OCR không cache theo keyframe: s2 hỏng giữa chừng thì lần sau gọi lại từ đầu; video có hơn 500 keyframe phải tăng `MAX_EXTERNAL_CALLS_PER_RUN`.
