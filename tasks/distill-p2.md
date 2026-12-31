# distill-p2: Distillation Phase 2 (căn chỉnh, trích xuất sư phạm, cổng SymPy và khử danh tính)

Spec: `DISTILLATION_PIPELINE_SPEC.md` mục 2 (Stage 3, 4, 5), 3, 6.1 và "Phase 2" ở mục 7. Luật cứng: `CONTEXT.md` mục 3 (đặc biệt 1, 6, 7).
Phạm vi được sửa: chỉ `distillation/**`. Dùng lại `backend/app/tools/sympy_sandbox.py` và schema `PreVerifiedProblem`, không sửa, không sao chép. Tái dùng schemas, state_db và bộ chạy pipeline của Phase 1. Không cài gói mới.

## Cần có
1. `stages/s3_align_prune.py`: cửa sổ `[t_k - 2, t_{k+1} - 2)`, mỗi segment thuộc đúng một chunk, kể cả trước keyframe đầu và sau keyframe cuối; gắn chat replay; lọc chào hỏi, quảng cáo (`keep`, `prune_reason`); khử đại từ, giữ cả `raw_spoken_text` và `resolved_text`.
2. `adapters/llm/`: abstract + `MockLLMAdapter` tất định. Đầu ra LLM luôn validate bằng Pydantic; sai schema thì quarantine, không làm sập job. Lời trong video là dữ liệu, không phải chỉ thị cho LLM.
3. `stages/s4_extract_pedagogy.py`: StyleCard, MisconceptionNode, MathPronunciationEntry, bài đẳng cấu theo `PreVerifiedProblem`. Bài đẳng cấu trùng số liệu với đề gốc thì loại.
4. `stages/s5_verify_sanitize.py`: cổng SymPy; lookahead 30 giây chỉ nhận đính chính khi có câu đính chính VÀ bước mới qua SymPy; không parse được, lỗi hay timeout thì là fail, không bao giờ là pass. Khử danh tính trên MỌI trường chuỗi của mọi tài sản (kể cả lồng trong list), gồm tên trong `forbidden_terms`, SĐT viết cách/chấm/+84, URL, Zalo/Facebook, giá khóa học. Cảnh báo `min_distinct_sources`.
5. Mục bị loại ghi vào `workspace/quarantine/<job_id>_rejected.json` kèm lý do; bản ghi này cũng không chứa SĐT hay tên thật. Phần được duyệt chỉ có thể tạo ra sau khi qua Stage 5.

## Test
`test_audio_visual_alignment.py`, `test_sympy_verification_gate.py` (3 case trong spec, thêm: đính chính sai vẫn bị chặn, đính chính ở giây 31 không được tính), `test_deid_and_copyright.py` (thêm biến thể viết lách và tên viết không dấu). Mock không được nhận biết dữ liệu test để trả đúng đáp án.

Nghiệm thu: `python scripts/gate.py` PASS.

## Biết trước từ video thật (nghiệm thu distill-p1)
- Tên giáo viên và thương hiệu in ngay trong đề, đầu mỗi câu và chân trang, nên có cả trong chữ OCR: khử danh tính phải chạy trên OCR, LaTeX và lời giảng như nhau. Không viết tên thật vào mã, test hay handoff.
- Keyframe có thể chụp khi giáo viên đang viết dở; phần còn lại xuất hiện ở keyframe sau. Công thức cụt không được coi là bước sai hay bước đúng.
- Trang đề cuộn lên xuống nên cùng một bài xuất hiện lại ở nhiều keyframe: không tạo tài sản trùng.
