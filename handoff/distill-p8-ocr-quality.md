# Handoff: distill-p8-ocr-quality

## Trạng thái
READY_FOR_REVIEW

## Đã xong
- `distillation/adapters/llm/structured_llm.py`: `GeminiClient.generate_json` nhận tùy chọn `response_schema` và gắn vào `generationConfig.responseSchema` (không ảnh hưởng các lời gọi LLM không truyền schema); `GeminiClient.identity` băm cả `response_schema` (canonical JSON).
- `distillation/adapters/ocr/vision_llm_ocr.py`: thay nguyên văn `OCR_INSTRUCTIONS`; khai báo `OCR_RESPONSE_SCHEMA` kiểu Gemini (`type: "OBJECT"`, đủ 4 khóa `required`, `problem_statement` `"nullable": True`) làm đổi `identity` của adapter; bắt phản hồi hỏng (sai JSON, sai schema chặt `strict=True, extra="forbid"`, chứa macro dấu LaTeX hoặc mã `\uXXXX` nguyên văn mà không báo nhầm LaTeX toán hợp lệ); tự gọi lại tối đa 2 lần thêm qua `GeminiClient` (giữ nhịp và trần `max_calls`), không đặt `usage.failure` khi lần thử lại cứu được, hết 3 lượt mới gọi `client.fail(...)` nêu đúng loại lỗi (không lộ nội dung phản hồi hay khóa); xóa chú thích `shortcut` cũ về cache.
- `distillation/stages/s2_keyframe_ocr.py`: thêm cache OCR từng ảnh cho adapter thật (có `identity`), khóa băm từ `(identity, SHA-256 ảnh)`, lưu nguyên tử bằng `atomic_write_json` tại `<workspace_dir>/ocr_cache/<key>.json`; tệp cache hỏng (lỗi đọc/UTF-8/JSON/schema/macro dấu/`\uXXXX`) tự bị bỏ qua và gọi lại adapter.
- `distillation/tests/test_real_adapters.py`: bổ sung đầy đủ test nghiệm thu cho từng mục trong brief.

## Đang dở
- Không còn.

## Quyết định và giả định
- Chỉ bật cache từng ảnh cho adapter có `identity` khác rỗng (như `VisionLLMOCRAdapter`), giữ nguyên hành vi theo lượt của `MockOCRAdapter`.
- Kiểm tra chuỗi lỗi `\uXXXX` và macro dấu LaTeX trên các chuỗi đã giải mã JSON (`board_latex_lines`, `problem_statement`, `annotations`) với xử lý chẵn/lẻ dấu `\` và ranh giới tên lệnh `(?![A-Za-z])` phân biệt hoa-thường.

## Lệnh test và kết quả thật
- `python -m pytest distillation/tests/test_real_adapters.py -v --durations=5` → `42 passed in 8.99s` (exit code 0).
- `python scripts/gate.py` → `20/20` file test PASS (tổng 674 test, `test_real_adapters.py` 42 passed in 10.76s, `test_keyframe_dedup.py` 8 passed in 10.64s, mọi file dưới 20s), quét placeholder/secret sạch, `GATE: PASS` (exit code 0).

## Việc tiếp theo
- Người điều phối nghiệm thu và đánh dấu `ACCEPTED` trong `HANDOFF.md`.
