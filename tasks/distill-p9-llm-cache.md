# distill-p9-llm-cache: LLM thật nối tiếp được, và sửa luật khớp cách đọc

## Bối cảnh (đo thật, 01/01/2027)
Đoạn 4 phút tốn 28 lần gọi LLM; video 94 phút ước 660 lần, vượt hạn mức 500 lần/ngày. Stage 3 và 4 không lưu giữa chừng nên hỏng là gọi lại từ đầu. 1/14 phản hồi Stage 4 hỏng JSON và bị bỏ luôn. Bảng cách đọc trống: 11/11 mục bị loại.

## Phạm vi file
- `distillation/adapters/llm/structured_llm.py`, `distillation/adapters/llm/base.py`, `distillation/adapters/llm/__init__.py`, `distillation/pipeline.py`
- `distillation/stages/s4_extract_pedagogy.py`
- `distillation/tests/test_real_adapters.py`, `distillation/tests/test_extract_pedagogy.py`, `handoff/distill-p9-llm-cache.md`
- KHÔNG đụng s5, s6, `cli.py`, `schemas/`, README: agent khác đang sửa.

## Việc cần làm
1. Cache từng lần gọi cho adapter LLM thật, lưu nguyên tử ở `<workspace_dir>/llm_cache/`. Khóa gồm identity của client, `task`, `instructions`, `data` và schema của `response_model`. Chỉ lưu phản hồi đã qua kiểm schema; đọc ra phải kiểm lại; tệp hỏng thì bỏ qua và gọi lại. Dùng lại `atomic_write_json`. Adapter mock không cache.
2. Phản hồi không khớp schema: gọi lại, tối đa 2 lần thêm, qua giữ nhịp và trần số lần gọi. Hết lượt vẫn ném `LLMOutputError` như hiện nay, không lộ nội dung phản hồi.
3. Lời nhắc Stage 4: với ý lý thuyết không viết được thành phép tính, để `sympy_check` là chuỗi rỗng; cấm phép kiểm vô nghĩa như `1 == 1`, `True`, hai vế giống nhau. Với ý tính toán, hai vế phải là hai cách tính khác nhau ra cùng kết quả. Giữ các ví dụ hiện có vẫn qua được cổng thật. `chunk` có ý lý thuyết vẫn phải đi tiếp được sang Stage 5 (không bị loại ở Stage 4 chỉ vì chuỗi rỗng).
4. Cách đọc: so khớp sau khi chuẩn hóa cả hai phía. Lời chép Whisper ghi "A1 bằng F chia cho M1", model viết "a một bằng ép chia m một": phải khớp. Chuẩn hóa: chữ hoa thường, số dính chữ ("a1", "2f") thành chữ và số đọc, "chia cho" và "chia", tên chữ cái ("ép" và "f", "em mờ"/"mờ" và "m"). Cửa sổ thời gian: từ keyframe của chunk trước (hoặc đầu video) tới keyframe này cộng 3 giây, vì thầy nói trước khi viết xong. Vẫn phải loại câu thầy KHÔNG nói, và phải phân biệt "a một" với "a hai". Luật `latex_pattern` nằm trong `newly_written_latex` giữ nguyên.
Không gọi API thật, không cài gói, không đọc `.env`.

## Nghiệm thu
- Test cho từng ý; gồm: job hỏng ở lần gọi LLM thứ N rồi chạy lại chỉ gọi từ lần thứ N, tính qua cả Stage 3 và Stage 4; đổi lời nhắc hoặc model thì cache không được dùng.
- `python scripts/gate.py` PASS, ghi kết quả thật vào handoff. Agent khác đang sửa s5/s6/cli: nếu test của họ đỏ tạm thời thì ghi lại, không sửa hộ.
