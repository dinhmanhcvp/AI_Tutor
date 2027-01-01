# distill-p9-llm-cache

Trạng thái: READY_FOR_REVIEW

## Đã xong
- `adapters/llm/base.py`: tách `parse_response` (lỗi chỉ nêu tên trường, không lộ nội dung).
- `adapters/llm/structured_llm.py`: `GeminiLLMAdapter(cache_dir, schema_retries=2)`. Cache từng lần gọi, khóa = identity client (model, base_url) + task + instructions + data + schema `response_model`. Chỉ lưu phản hồi qua schema, đọc ra kiểm lại, tệp hỏng/khóa lệch thì gọi lại và ghi đè (`atomic_write_json`). Phản hồi sai schema: gọi lại tối đa 2 lần, mỗi lần qua giữ nhịp và trần; hết lượt ném `LLMOutputError`. Mock không cache.
- `adapters/llm/__init__.py`: `build_llm_adapter` đặt cache ở `<workspace_dir>/llm_cache`.
- `stages/s4_extract_pedagogy.py`: lời nhắc cho ý lý thuyết (`sympy_check` rỗng, cấm `1 == 1`/`True`/hai vế giống nhau; ý tính toán hai vế là hai cách tính khác nhau). Claim rỗng vẫn qua Stage 4. Cách đọc: chuẩn hóa cả hai phía (`_spoken_norm`: số dính chữ, số bằng chữ, tên chữ cái, "chia cho"→"chia"); cửa sổ từ keyframe chunk trước (hoặc đầu video) tới keyframe + 3 s.
- Test thêm ở `test_real_adapters.py`, `test_extract_pedagogy.py`.
- `pipeline.py` không cần sửa.

## Quyết định và giả định
- Tên chữ cái là bảng cố định (a–y, một số cách đọc); "em" đơn lẻ cũng thành `m` ở cả hai phía nên có thể khớp thừa khi thầy nói "em" thật, đổi lại "em mờ"/"em" đều khớp `m`. Số ghép chỉ xử lý "mười X".
- Test tiếp tục sau lỗi: video thử chỉ có 2 lần gọi LLM (1 Stage 3, 1 Stage 4), nên test cho hỏng ở lần 2 và chạy lại đúng 1 lần gọi; checkpoint Stage 3 vẫn tự nó giữ Stage 3, cache là lớp thứ hai.

## Lệnh test
- `pytest test_extract_pedagogy.py test_real_adapters.py`: 76 passed.
- `python scripts/gate.py`: GATE: PASS (s5/s6/cli không đỏ).
