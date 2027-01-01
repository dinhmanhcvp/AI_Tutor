# Handoff: distill-p2a

- **Trạng thái**: DOING

- **Đã xong**:
  - `distillation/adapters/llm/mock_align.py`
  - `distillation/stages/s3_align_prune.py`
  - `distillation/tests/test_audio_visual_alignment.py`

- **Đang dở**:
  - Chạy nghiệm thu `python -m pytest distillation/tests/test_audio_visual_alignment.py -q` và `python scripts/gate.py`.

- **Quyết định và giả định**:
  - Giữ đủ `TranscriptSegment` trong `chunk.transcript_segments` để bảo toàn phân hoạch 1-1 không rớt/trùng segment theo `start_sec`; bỏ riêng câu quảng cáo/nhiễu khỏi `chunk.raw_spoken_text` và `resolved_text`, đánh dấu `keep=False` kèm `prune_reason` khi chunk chỉ còn nhiễu hoặc không có tiếng nói.
  - Dùng `Decimal` cho biên cửa sổ `[t_k - 2, t_{k+1} - 2)` để không trượt biên dấu phẩy động.
  - Chặn công thức bịa trên cả khối LaTeX bọc `$` lẫn công thức không bọc `$`, đối chiếu theo lát cắt token toán học với bảng viết và lời nói (gồm cả cách đọc công thức tiếng Việt).

- **Lệnh test và kết quả thật**:
  - Đang chạy kiểm thử nghiệm thu.

- **Việc tiếp theo**:
  - Xác nhận kết quả pytest & gate.py, chuyển trạng thái sang `READY_FOR_REVIEW`.
