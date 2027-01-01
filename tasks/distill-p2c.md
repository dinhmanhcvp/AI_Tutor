# distill-p2c: Stage 5, cổng SymPy và khử danh tính

Đọc trước: `tasks/distill-p2.md` (yêu cầu chung và "Biết trước từ video thật"), `distillation/schemas/extraction.py` (hợp đồng giữa các stage, do người điều phối chốt), `distillation/adapters/llm/base.py`, `distillation/stages/base.py`, `distillation/schemas/aligned.py`. Xem `s1_asr_prosody.py` chỉ để lấy mẫu cách viết một stage (execute, compute_input_hash, load_cached, ghi atomic); không đọc `s2_keyframe_ocr.py`.
Ba phần p2a, p2b, p2c chạy song song, nên chỉ sửa đúng file liệt kê ở Phạm vi. Cần đổi hợp đồng, `__init__.py`, config hay pipeline thì ghi vào handoff, không tự sửa. Không cài gói.
Đọc thêm `backend/app/tools/sympy_sandbox.py` (chỉ gọi, không sửa), import qua `distillation/backend_bridge.py`.

Phạm vi: `distillation/stages/s5_verify_sanitize.py`, `distillation/deidentify.py`, `distillation/tests/test_sympy_verification_gate.py`, `distillation/tests/test_deid_and_copyright.py`, `handoff/distill-p2c.md`.

## Cần có
1. `VerifySanitizeStage(BasePipelineStage)`, `stage_name = "s5_verify_sanitize"`, sandbox tiêm vào được, đọc `ExtractionStageOutput` ở `context.artifacts["s4_extract_pedagogy"]`, trả `VerifiedAssets`. `compute_input_hash` phụ thuộc `forbidden_terms` và `min_distinct_teacher_sources`.
2. Cổng: claim, `counterexample_check`, từng `verified_steps[].sympy_check` của bài đẳng cấu. Rỗng, không parse được, lỗi, timeout đều là FAIL. Biểu thức luôn đúng không mang thông tin (`True`, `1 == 1`, `x - x`) cũng là FAIL. `correct_option` phải khớp lời giải khi kiểm được; không kiểm được thì FAIL. Tài sản dựa trên claim bị loại (`source_claim_ids`) cũng bị loại; `source_claim_ids` trỏ tới claim không tồn tại là FAIL. `sympy_verified` và `verified` chỉ do stage này đặt True.
3. Lookahead: claim sai ở giây t được thay khi trong `(t, t+30]` có CẢ câu đính chính trong lời nói ("à nhầm dấu", "sửa lại", ...; không nhận "các em hay nhầm dấu", "không nhầm đâu") VÀ claim sau đó cùng `group_key` qua SymPy. Đúng 30 giây tính, 31 giây không.
4. Khử danh tính trên MỌI chuỗi của mọi tài sản và của bản ghi quarantine, đệ quy cả list, dict, key, id: tên trong `forbidden_terms` (không phân biệt hoa thường, dấu, Unicode NFC/NFD, ký tự zero-width, chèn dấu chấm hoặc khoảng trắng giữa chữ); SĐT viết liền, cách, chấm, +84, đọc bằng chữ ("không chín một hai..."); URL, email, Zalo/Facebook/Telegram, mã giảm giá, giá khóa học ("500k", "1 triệu 2"), câu quảng cáo. Câu quảng cáo thì loại cả tài sản; tên lẻ thì thay bằng từ trung tính.
   Không phá nội dung Toán/Lý: "0,912 s", "x = 0912", "3.10^8 m/s", "1,2 tấn", "96 m", LaTeX phải giữ nguyên. Sau khi thay, biểu thức SymPy và LaTeX của tài sản phải còn qua cổng, không thì loại.
5. Bước quét cuối: dò lại toàn bộ JSON đầu ra, còn sót thì loại tài sản đó (fail-closed).
6. Ghi `workspace/quarantine/<job_id>_rejected.json` (atomic, gộp cả `rejected` từ stage 4), đã khử danh tính. Chạy lại không nhân đôi mục.
7. Cảnh báo vào `warnings` khi số `source_teacher_id` khác nhau trong StateDB ít hơn `min_distinct_teacher_sources`. Cần truy vấn StateDB mới thì đọc bằng API sẵn có; thiếu thì ghi handoff.

Test: 3 case của spec mục 6.1, đính chính sai vẫn bị chặn, đính chính ở giây 31, mỗi loại biến thể ở mục 4 (cả phía không được phá), sandbox timeout (giả lập, không sleep). Dùng tên giáo viên bịa.
Nghiệm thu: `python -m pytest distillation/tests/test_sympy_verification_gate.py distillation/tests/test_deid_and_copyright.py -q` PASS, mỗi file dưới 20 giây.
