# distill-p3c: nối 7 stage, CLI, e2e
Trạng thái: READY_FOR_REVIEW

Đã xong: `distillation/cli.py`, `pipeline.py` (`build_pipeline`, dấu vân tay forbidden_terms `s5_terms.sha256`), `stages/__init__.py`, `adapters/llm/__init__.py` (`build_llm_adapter`), `tests/test_cli_e2e.py`, nhóm `distillation` trong `pyproject.toml`.

Quyết định:
- `export-to-tutor` vẫn xuất các job hợp lệ khi có job bị từ chối, và trả mã 1. Bản xuất đó thay bản cũ nên không còn nội dung của job bị từ chối.
- `batch` chạy lại video cũ với ROI/chat đã lưu.
- `--mock` ép asr/ocr/llm về mock; không có `--mock` thì theo cấu hình, ocr/llm khác mock bị báo lỗi.

Giới hạn: `--mock` với video thật dùng OCR giả nên kết quả không phải nội dung video. Chỉ che tên có trong `forbidden_terms`. Chưa thử console cp1252 thật (đã thử qua pipe cp1252).

Test: `python -m pytest distillation/tests/test_cli_e2e.py -q` -> 4 passed, 3.7s.
