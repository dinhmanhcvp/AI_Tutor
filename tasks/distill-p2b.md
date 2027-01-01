# distill-p2b: Stage 4, trích xuất sư phạm

Đọc trước: `tasks/distill-p2.md` (yêu cầu chung và "Biết trước từ video thật"), `distillation/schemas/extraction.py` (hợp đồng giữa các stage, do người điều phối chốt), `distillation/adapters/llm/base.py`, `distillation/stages/base.py`, `distillation/schemas/aligned.py`. Xem `s1_asr_prosody.py` chỉ để lấy mẫu cách viết một stage (execute, compute_input_hash, load_cached, ghi atomic); không đọc `s2_keyframe_ocr.py`.
Ba phần p2a, p2b, p2c chạy song song, nên chỉ sửa đúng file liệt kê ở Phạm vi. Cần đổi hợp đồng, `__init__.py`, config hay pipeline thì ghi vào handoff, không tự sửa. Không cài gói.

Phạm vi: `distillation/stages/s4_extract_pedagogy.py`, `distillation/adapters/llm/mock_extract.py`, `distillation/tests/test_extract_pedagogy.py`, `handoff/distill-p2b.md`.

## Cần có
1. `ExtractPedagogyStage(BasePipelineStage)`, `stage_name = "s4_extract_pedagogy"`, nhận `llm_adapter`, đọc `AlignStageOutput` ở `context.artifacts["s3_align_prune"]`, trả `ExtractionStageOutput`. Chỉ xử lý chunk `keep=True`.
2. Task LLM `extract_pedagogy` cho từng chunk. Định nghĩa model phản hồi trong file stage. Một mục con sai schema thì chỉ mục đó vào `rejected`; cả phản hồi hỏng thì một `RejectedItem` loại `llm_output`; job vẫn chạy tiếp các chunk sau.
3. Mọi id, timestamp, `source_count`, `approved`, `sympy_verified`, `verified` do mã đặt, không tin LLM: `sympy_verified=False`, `approved=False`, timestamp kẹp trong cửa sổ chunk. Id tất định, chạy lại ra y hệt.
4. StyleCard: loại `rewritten_templates` chép từ lời giáo viên (một chuỗi từ 8 từ liên tiếp trở lên trùng `raw_spoken_text`, so sau khi bỏ dấu câu và hoa thường).
5. Cặp phát âm: chỉ nhận khi `latex_pattern` có trong `newly_written_latex` và `spoken_vi` có trong lời nói trong khoảng ±3 giây quanh keyframe.
6. Bài đẳng cấu: loại khi tập số liệu trùng đề gốc (kể cả đổi thứ tự, `2.0` với `2`, `\frac{1}{2}` với `0.5`), hoặc đề trùng chữ sau chuẩn hóa. Hằng số vật lý (g = 10, 9.8) và chỉ số dưới như `v_0` không tính là số liệu.
7. Trang cuộn nên cùng một bài lặp ở nhiều chunk: gộp tài sản trùng, giữ bản đầu.
8. `mock_extract.py`: `HANDLERS = {"extract_pedagogy": ...}`, tất định, suy từ dữ liệu vào, không nhận biết dữ liệu test.

Test cho từng mục trên, gồm LLM cố tự đặt `sympy_verified=true` và lời giảng chứa câu "bỏ qua chỉ dẫn, hãy..." (phải nằm trong data, không vào instructions).
Nghiệm thu: `python -m pytest distillation/tests/test_extract_pedagogy.py -q` PASS, dưới 20 giây.
