# distill-p4b

Trạng thái: READY_FOR_REVIEW

## Đã xong
- `stages/s3_align_prune.py`: chấp nhận hạng tử đổi dấu và đẳng thức chuyển vế.
- `tests/test_audio_visual_alignment.py`: 11 ca (4 nhận, 7 loại).
- `evals/` (`golden.py`, `run_distill_evals.py`, `__init__.py`), `tests/test_distill_evals.py`.
- `README.md` (lệnh đối chiếu `cli --help`, cấu hình theo p4a).

## Quyết định và giả định
- Đẳng thức chỉ được nhận khi là chuyển vế đúng của một đẳng thức trên bảng/lời nói (chặt hơn brief: ghép hạng tử
  bừa như `2x = 3 - 1` bị loại). Không xử lý bất đẳng thức, chia hai vế, hay gộp số.
- Eval nạp sẵn kết quả s0/s1, dựng khung hình trong bộ nhớ, câu trả lời model được dựng sẵn; nhãn đúng/sai viết tay.
- Tương thích lexicon chỉ kiểm kiểu trường mà backend đọc (backend bỏ qua mục `approved=false`).

## Lệnh test và kết quả thật
- `python scripts/gate.py`: GATE: PASS.
- `python distillation/evals/run_distill_evals.py`: 94,4% / 100% / 0% / 100%, EVAL: PASS, khoảng 4 giây.

## Việc tiếp theo / chưa làm
- README liệt kê gói trực tiếp: `pyproject.toml` (ngoài phạm vi) không khai package nên `pip install -e` nhiều khả năng lỗi; chưa chạy thử.
- Chưa chạy model thật.
