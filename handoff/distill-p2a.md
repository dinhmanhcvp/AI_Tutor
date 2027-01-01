# Handoff: distill-p2a

- **Trạng thái**: READY_FOR_REVIEW

- **Đã xong**:
  - `distillation/adapters/llm/mock_align.py` (`HANDLERS = {"resolve_deictic": resolve_deictic}`, `build_mock_align_adapter`, tất định từ cú pháp LaTeX trên bảng).
  - `distillation/stages/s3_align_prune.py` (`AlignPruneStage`, `stage_name = "s3_align_prune"`, cửa sổ `[t_k - 2, t_{k+1} - 2)`, phân hoạch 1-1 cho segment và chat, xử lý không có bảng `no_board`, lọc nhiễu từng segment không lọc nhầm câu đề STEM, khử đại từ tách `instructions`/`data`, chặn công thức bịa và fallback an toàn khi LLM lỗi, ghi JSON atomic).
  - `distillation/tests/test_audio_visual_alignment.py` (20 test bao phủ biên `t-2`, fuzz phân hoạch có seed, không có keyframe, trộn quảng cáo/lời giảng, từ khóa bẫy STEM, cô lập `instructions`/`data`, 5 chế độ LLM hỏng, công thức bịa có/không bọc `$`, cache rerun và chống ReDoS).

- **Đang dở**: Không còn.

- **Quyết định và giả định**:
  - Giữ đủ `TranscriptSegment` đã phân vào cửa sổ ở `chunk.transcript_segments` để bảo toàn phân hoạch 1-1 không rớt/trùng segment; loại riêng câu quảng cáo/chào hỏi/kêu gọi tương tác khỏi `chunk.raw_spoken_text` và `resolved_text`. Chunk không có lời nói (`no_speech`) hoặc chỉ còn nhiễu được đánh dấu `keep=False` kèm `prune_reason`.
  - Tính mốc biên `t_k - 2` bằng `Decimal` kết hợp `bisect_right` để tránh trượt biên dấu phẩy động IEEE-754.
  - Kiểm chứng công thức trong `resolved_text` (cả trong `$...$` lẫn không bọc `$`) theo lát cắt token toán học đối chiếu với LaTeX bảng và lời nói (gồm cả cách đọc số/toán tử tiếng Việt), dùng tập ký tự toán tử/hạng tử rời nhau hoàn toàn để quét tuyến tính `O(N)`.
  - Đúng phạm vi brief: chỉ tạo/sửa 4 file trong Phạm vi; nếu người điều phối muốn re-export `AlignPruneStage` hay `mock_align.HANDLERS` qua `__init__.py` thì cập nhật ở bước tích hợp chung.

- **Lệnh test và kết quả thật**:
  - `python -m pytest distillation/tests/test_audio_visual_alignment.py -q` → `20 passed in 1.27s` (exit 0).
  - `python scripts/gate.py` → `GATE: PASS` (exit 0; toàn bộ 18 file test `backend/` + `distillation/` đều PASS, trong đó `test_audio_visual_alignment.py`: `20 passed in 2.76s`, `test_cli_e2e.py`: `4 passed in 12.39s`).

- **Việc tiếp theo**:
  - Người điều phối nghiệm thu `distill-p2a` và tích hợp xuất khẩu symbol vào `__init__.py` / pipeline chung nếu cần.
