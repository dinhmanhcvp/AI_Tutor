# core-p3f: trạng thái đầy đủ cho studio và sân khấu vào muộn

## Phạm vi file
`backend/app/main.py`, `core/session_manager.py`, `core/stream_harness.py`, `core/comment_triage.py`, `core/audio_choreographer.py`, `adapters/stage/websocket_stage.py`, `schemas/ws_events.py`, `agents/tutor_persona_agent.py`, `frontend/lib/`, `frontend/app/stage/`, `frontend/app/studio/`, test tương ứng, `handoff/core-p3f-studio-state.md`. Không cài gói.

## Việc cần làm
1. Mỗi `OPERATOR_COMMAND` mang `request_id` tùy chọn; máy chủ trả `COMMAND_RESULT {request_id, ok, reason?}` chỉ cho client gửi lệnh. Giao diện bỏ cách đoán `ERROR` trong 4 giây.
2. Studio vào muộn nhận một ảnh chụp `STUDIO_SNAPSHOT`: đang tạm dừng không, chế độ duyệt, giờ bắt đầu, câu hỏi chờ, hàng đợi thầy cô (mục `urgent_wellbeing` đứng đầu), nhật ký chặn gần nhất (tối đa 50), kết quả buổi vừa xong. Chỉ gửi sau khi xác thực. Bình luận thô không tới stage.
3. Stage vào muộn hoặc OBS tải lại: nhận đề và các bước bảng đã hiện của câu đang chữa, không phụ thuộc `sessionStorage`.
4. `SKIP_STEP` ngắt tiếng trên `/stage` ngay, không đợi khối mới.
5. Nhãn `board_highlight_region` cắt ở ranh giới từ.
6. START chọn được câu: `GET /api/problems` (chỉ với mã studio trong header `Authorization: Bearer`, so bằng `hmac.compare_digest`; kiểm `Origin` nếu có) trả mã, đề, môn, đã kiểm chứng chưa; START nhận `problem_ids` theo thứ tự và `stream_mode` (TRAP_HUNT, EXAM_WALKTHROUGH). Bỏ trống thì như cũ. Từ chối mã lạ, trùng, đề chưa kiểm chứng. Giao diện `/studio` trước buổi: danh sách câu để chọn và đổi thứ tự, chọn kiểu buổi bằng lời thường.
7. Mời làm bài thử: phần lớn người xem dùng điện thoại nên không tự quét được mã QR trên chính màn hình đó. Màn CTA hiện thêm đường dẫn ngắn, dễ gõ (từ `PUBLIC_WEB_URL`, backend gửi trong board action), và lời nói nhắc cả hai cách.

## Nghiệm thu
Test backend và giao diện cho từng mục; `npm run typecheck`, `npm test`, `npm run build` qua. Các probe (chỉ chạy): `probe_p3b.py`, `probe_p3e.py`, `probe_chaos_llm.py` đều `ĐẠT 0`. Giữ phong cách giao diện hiện có và quy tắc ở `tasks/core-p3d-ui.md`.
