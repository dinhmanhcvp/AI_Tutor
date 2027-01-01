# distill-p10-theory-review: hàng chờ duyệt cho nội dung lý thuyết

## Quyết định của chủ dự án (01/01/2027)
Lỗi sai và bài tập LÝ THUYẾT mà SymPy không kiểm được thì giữ riêng, chờ chủ dự án duyệt; không tự vào kho. Hiện chúng bị cách ly với lý do `trivially true...`, `check is not a comparison`, `depends on a claim that is missing or was rejected`.

## Phạm vi file
- `distillation/stages/s5_verify_sanitize.py`, `distillation/stages/s6_index_export.py`, `distillation/cli.py`, `distillation/config.py` (chỉ nếu cần đường dẫn), `distillation/schemas/`, `distillation/README.md`
- Test tương ứng của các file trên, `handoff/distill-p10-theory-review.md`
- KHÔNG đụng s4, `adapters/`, `pipeline.py`, backend: agent khác đang sửa. Cần thì ghi vào handoff.

## Việc cần làm
1. Stage 5: misconception hoặc problem vào hàng chờ khi mọi lý do trượt chỉ là "không kiểm được" (kể cả claim nó dựa vào): chuỗi kiểm rỗng, không phải phép so sánh, hoặc hiển nhiên đúng. KHÔNG vào hàng chờ, vẫn cách ly, khi: SymPy tính ra SAI, sai đáp án, vượt giới hạn/không an toàn, claim bị thầy tự sửa, hoặc trượt khử danh tính. Mục chờ phải qua cùng bộ khử danh tính như mục thường. Ghi nguyên tử `<workspace_dir>/review/<job_id>_pending.json`; chạy lại thì thay mới, không còn mục thì tệp rỗng. Mục chờ không nằm trong các danh sách đã kiểm chứng, không được gắn `sympy_verified`/`verified` là true. Kết quả cache cũ của Stage 5 không được dùng lại.
2. CLI `review-pending --job-id <job>`: lần lượt hiện từng mục chưa quyết bằng tiếng Việt dễ đọc (lỗi sai: tên, biểu hiện, nguyên nhân, cách gỡ; bài tập: đề, phương án, đáp án, giải thích bẫy), hỏi duyệt / bỏ / để sau / thoát. Lưu ngay sau mỗi mục vào `<workspace_dir>/review/decisions.json`, khóa là băm NỘI DUNG mục: nội dung đổi thì phải duyệt lại; hai job cùng nội dung chỉ hỏi một lần. Tệp quyết định hỏng: báo lỗi, không ghi đè. Không có stdin tương tác thì thoát, không tự duyệt.
3. `export-to-tutor`: mục ĐÃ DUYỆT ghi vào tệp riêng `reviewed_theory.json` (`version`, `misconceptions`, `problems`), cờ kiểm chứng SymPy vẫn false và có `human_approved: true`. Không trộn vào `misconception_graph.json` hay `isomorphic_problems.json`. Mục bỏ hoặc chưa quyết không xuất, chỉ báo số lượng. Vẫn kiểm `forbidden_terms` và mã giáo viên như các tệp khác, và cùng cơ chế thay thư mục nguyên tử.
4. `status` in thêm số mục chờ duyệt. README thêm mục ngắn về cách duyệt.
Không cài gói, không gọi API.

## Nghiệm thu
- Test cho từng ý, nhất là: phép kiểm SAI (`2 == 3`) không bao giờ vào hàng chờ; claim rỗng thì vào; tên cấm trong mục lý thuyết bị cách ly; chưa duyệt thì không xuất; sửa một chữ sau khi duyệt thì phải duyệt lại.
- `python scripts/gate.py` PASS, ghi kết quả thật vào handoff. Agent khác đang sửa s4/adapters: nếu test của họ đỏ tạm thời thì ghi lại, không sửa hộ.
