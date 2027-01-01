# distill-p3c: nối đủ 7 stage, CLI và bài thử trọn quy trình

Spec: `DISTILLATION_PIPELINE_SPEC.md` mục 5 và 6.2. Đọc: `distillation/pipeline.py`, `distillation/config.py`, `distillation/stages/__init__.py`, phần khai báo lớp và `__init__` của s3, s4, s5, s6, `handoff/distill-p2a.md`, `p2b`, `p2c`, `p3a`. Không đọc `s2_keyframe_ocr.py`, không đọc trọn các stage.
Phạm vi: `distillation/cli.py`, `distillation/pipeline.py`, `distillation/stages/__init__.py`, `distillation/adapters/llm/__init__.py`, `distillation/tests/test_cli_e2e.py`, `pyproject.toml` (chỉ thêm nhóm tùy chọn `distillation` gồm gói đã cài sẵn: chromadb, typer, rich, opencv, numpy, faster-whisper), `handoff/distill-p3c.md`. Sửa stage nào thì ghi handoff, không tự sửa. Không cài gói.

## Cần có
1. Hàm dựng pipeline đủ s0..s6 theo settings; `llm_provider="mock"` dùng `MockLLMAdapter` với HANDLERS của `mock_align` và `mock_extract`. Provider khác: báo lỗi rõ là chưa có (Phase 4), không lặng lẽ chạy mock.
2. CLI typer + rich, chạy bằng `python -m distillation.cli`:
   - `run --video --teacher-id --subject [--roi x1,y1,x2,y2] [--exclude x1,y1,x2,y2 (lặp được)] [--chat] [--mock]`.
   - `batch --manifest` (csv: video,teacher_id,subject): video đã xong thì bỏ qua, một video hỏng không dừng cả lô, mã thoát khác 0 nếu có video hỏng, in tổng kết.
   - `status`: tiến độ từng job, số mục qua cổng và số bị cách ly.
   - `review-quarantine --job-id`: chỉ in, không tự xóa.
   - `export-to-tutor --out --min-sources`: gom MỌI job xong, gọi `export_assets`. Artifact s5 cũ hơn cấu hình `forbidden_terms` hiện tại thì từ chối job đó và bảo chạy lại.
   Lỗi thường gặp (file không có, ROI sai, job không tồn tại) in một câu tiếng Việt dễ hiểu, mã thoát 1, không traceback. Chạy được trên console Windows cp1252 khi KHÔNG đặt `PYTHONUTF8`.
3. Không lệnh nào in tên trong `forbidden_terms` hay nội dung `.env`.
4. E2E: fixture tự sinh mp4 20 giây bằng ffmpeg/OpenCV có 3 bước viết bảng và âm thanh; chạy CLI qua `CliRunner`: `run --mock` rồi `export-to-tutor` vào thư mục tạm; đủ tệp đích, đọc được bằng `ProblemBank` của backend, và bằng `StyleRetriever`, `MisconceptionLookup` trong `backend/app/tools/distilled_knowledge.py`. Chạy lần hai bỏ qua mọi stage. Tiêm tên bịa và SĐT vào lời giảng, không có trong tệp nào xuất ra.

Test dưới 20 giây. Nghiệm thu: `python scripts/gate.py` PASS.
