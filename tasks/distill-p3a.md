# distill-p3a: Stage 6, gộp và xuất tài sản

Spec: `DISTILLATION_PIPELINE_SPEC.md` Stage 6. Đọc: `distillation/schemas/extraction.py` (`VerifiedAssets`), `distillation/schemas/distilled.py`, `ProsodyStats` và `ASRStageOutput` trong `schemas/raw.py`, `distillation/stages/base.py`, `backend/app/core/text_embedding.py`, `backend/app/schemas/problem.py` (`ProblemBank`). Không đọc `s2_keyframe_ocr.py`.
Phạm vi: `distillation/stages/s6_index_export.py`, `distillation/tests/test_index_export.py`, `handoff/distill-p3a.md`. Agent khác đang làm stage 3, 5 và `backend/`. Cần sửa file chung thì ghi handoff. Không cài gói, không tải model (không dùng embedding mặc định của ChromaDB vì nó tự tải ONNX).

## Cần có
1. Hàm thuần `export_assets(jobs, out_dir, *, min_sources=1) -> ExportReport`. `jobs`: danh sách `JobExport(assets: VerifiedAssets, asr: ASRStageOutput, segments: list[PedagogicalSegment])` định nghĩa trong file này. CLI (phần sau) sẽ gọi cho mọi job DONE. Lớp `IndexExportStage(BasePipelineStage)`, `stage_name="s6_index_export"`, chỉ ghi vào `workspace/artifacts/<job_id>/export/` cho riêng job đó, KHÔNG ghi thẳng `backend/data/distilled`.
2. Kết quả trong `out_dir`, định dạng `{"version": "1.0.0", "items": [...]}`: `style_cards.json`, `misconception_graph.json`, `math_tts_lexicon.json`; `pacing_telemetry.json` là một `PacingTelemetry`; `isomorphic_problems.json` đúng schema `ProblemBank` (không có bài nào thì không ghi file, ghi cảnh báo). Thư mục `chroma_style_db/`, collection `style_cards`, metadata `fsm_state, subject, topic_tag, trigger_situation, embedding_name`, document là JSON của card, embedding từ `embed_text(trigger_situation + " " + pedagogical_move)`.
3. Chốt chặn: từ chối mục `sympy_verified=False` hoặc `verified=False` (báo lỗi, không lặng lẽ xuất). Ít hơn `min_sources` nguồn khác nhau thì dừng, không ghi gì.
4. Gộp misconception cùng `subject` khi cosine > 0.88 trên `embed_text(trap_name + root_cause)`: cộng `observed_frequency`, hợp danh sách không trùng, giữ bản ví dụ đã kiểm chứng. Gộp không phụ thuộc thứ tự job. StyleCard trùng: `source_count` là số `source_teacher_id` KHÁC nhau, không phải số video.
5. Từ điển đọc: cộng tần suất theo `(latex_pattern, spoken_vi, domain)`. Chỉ xuất mục tần suất từ 2 hoặc `approved=True`. Một pattern có nhiều cách đọc thì giữ cách nhiều nhất, báo xung đột. Hồi quy với normalizer: mục làm lời đọc còn ký tự LaTeX (`FORBIDDEN_LATEX_CHARS`) thì loại. Không tự đặt `approved=True`.
6. Telemetry: P50/P75 thật từ dữ liệu, video trùng job_id không tính hai lần; không có dữ liệu thì không chia cho 0.
7. Chạy lại cho ra JSON y hệt và chroma không nhân đôi. Ghi atomic: xuất ra thư mục tạm cạnh `out_dir` rồi thay, lỗi giữa chừng thì bản cũ còn nguyên. Không xóa file lạ của người dùng trong `out_dir`. Trên Windows, chroma giữ khóa file: phải đóng client trước khi thay thư mục, và test điều này.
8. Tên `source_teacher_id` không xuất ra file nào.

Test mỗi mục, dưới 20 giây. Nghiệm thu: `python -m pytest distillation/tests/test_index_export.py -q` PASS.
