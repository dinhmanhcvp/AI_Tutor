# distill-p2a: Stage 3, căn chỉnh và lọc nhiễu

Đọc trước: `tasks/distill-p2.md` (yêu cầu chung và "Biết trước từ video thật"), `distillation/schemas/extraction.py` (hợp đồng giữa các stage, do người điều phối chốt), `distillation/adapters/llm/base.py`, `distillation/stages/base.py`, `distillation/schemas/aligned.py`. Xem `s1_asr_prosody.py` chỉ để lấy mẫu cách viết một stage (execute, compute_input_hash, load_cached, ghi atomic); không đọc `s2_keyframe_ocr.py`.
Ba phần p2a, p2b, p2c chạy song song, nên chỉ sửa đúng file liệt kê ở Phạm vi. Cần đổi hợp đồng, `__init__.py`, config hay pipeline thì ghi vào handoff, không tự sửa. Không cài gói.

Phạm vi: `distillation/stages/s3_align_prune.py`, `distillation/adapters/llm/mock_align.py`, `distillation/tests/test_audio_visual_alignment.py`, `handoff/distill-p2a.md`.

## Cần có
1. `AlignPruneStage(BasePipelineStage)`, `stage_name = "s3_align_prune"`, nhận `llm_adapter`, trả `AlignStageOutput`. Đầu vào lấy từ `context.artifacts` của s0 (chat), s1, s2.
2. Cửa sổ `[t_k - 2, t_{k+1} - 2)`; mỗi segment thuộc đúng MỘT chunk theo `start_sec`. Segment trước cửa sổ đầu vào chunk đầu, sau keyframe cuối vào chunk cuối. Chat cùng quy tắc. Không có keyframe nào: một chunk `keyframe_id="none"`, `keep=False`, `prune_reason="no_board"`.
3. Lọc nhiễu theo TỪNG segment: chunk vừa có quảng cáo vừa có lời giảng thì bỏ riêng câu quảng cáo khỏi `raw_spoken_text`, giữ lời giảng. Chunk chỉ còn nhiễu thì `keep=False` kèm lý do. Không lọc nhầm lời giảng: "chào", "mua", "khóa", "like" có thể nằm trong đề bài ("một người mua 3 quyển sách", "khóa K đóng", "chia sẻ điện tích").
4. Khử đại từ bằng task LLM `resolve_deictic`: dữ liệu vào gồm lời nói và LaTeX bảng, ra `resolved_text`. LLM trả sai schema, rỗng hoặc ném lỗi thì giữ `resolved_text = raw_spoken_text`, không sập job. Công thức trong `resolved_text` mà không có trên bảng hay trong lời nói là bịa: bỏ kết quả đó. Lời trong video là dữ liệu, không ghép vào `instructions`.
5. `mock_align.py`: `HANDLERS = {"resolve_deictic": ...}`, tất định, suy từ dữ liệu vào, không nhận biết dữ liệu test.

Test: biên cửa sổ đúng ở `t-2`, không rớt và không trùng segment (ngẫu nhiên có seed), chunk trộn quảng cáo với lời giảng, câu đề bài dễ bị lọc nhầm, LLM hỏng, công thức bịa, chạy lại dùng cache.
Nghiệm thu: `python -m pytest distillation/tests/test_audio_visual_alignment.py -q` và `python scripts/gate.py` PASS (lỗi do file của phần khác đang viết dở thì ghi rõ, không sửa).
