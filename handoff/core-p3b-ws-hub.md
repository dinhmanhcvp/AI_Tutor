# core-p3b-ws-hub

Trạng thái: READY_FOR_REVIEW

## Đã xong
`backend/app/main.py`, `backend/app/core/session_manager.py`, `backend/app/core/diagnostic.py`, `backend/app/adapters/stage/websocket_stage.py`, `backend/tests/test_ws_hub.py`

## Giao thức (cho giao diện)
- Client gửi `{"event", "payload", "session_id"?}`. Studio gửi đầu tiên `AUTH` `{token}` (hạn 5 giây); đúng thì nhận `FSM_STATE_CHANGED`, sai thì đóng mã 1008. Sau đó chỉ nhận `OPERATOR_COMMAND`. Stage chỉ nhận `BLOCK_PLAYBACK_FINISHED` `{block_id}`, nên gửi kèm `session_id`.
- Vào giữa buổi: nhận `FSM_STATE_CHANGED`, `POLL_UPDATED`, `TIMELINE_BLOCK` (nếu có). `TIMELINE_BLOCK` luôn kèm `elapsed_ms` (0 khi phát trực tiếp).
- Tắt tiếng khẩn cấp: `EMERGENCY_FALLBACK` `{"mute": true}` tới trước block chờ. Lỗi: `ERROR` `{"reason"}`.
- `SESSION_ENDED` do SessionManager phát đúng một lần, sau khi xuất báo cáo; stage chỉ thấy `status` (completed/stopped/error), studio thấy thêm `error`, `report`, `report_error`. Bản của harness bị bỏ qua.

## Quyết định và giả định
- `/ws/stage` dùng danh sách cho phép 5 sự kiện, sự kiện mới mặc định chỉ tới studio.
- `Origin` thiếu cũng bị từ chối. Thêm nguồn ngoài localhost bằng biến `ALLOWED_ORIGINS` (phân cách dấu phẩy), khai ở `ServerSettings` trong `main.py`.
- `START` chạy cả ngân hàng đề trong thiết lập, không nhận tham số chọn đề.
- Client treo: đầy 256 tin hoặc một lần gửi quá 10 giây thì bị ngắt.

## Cần đổi ở phần khác (chưa sửa)
- `ws_events.py`: thêm `ERROR`, `AUTH` vào `WSEventType`.
- `stream_harness.py`: `_ingestion_loop` chết vì một lỗi của `fetch_new_comments`/triage thì không hồi phục; hiện manager chỉ báo studio ở lần đổi trạng thái kế tiếp (đọc `_ingestion_task`). Nên bắt lỗi và thử lại. Lỗi ở lần `_ingest_once` cuối còn làm buổi đã xong bị ghi `error`.
- `stream_harness.py` chưa gọi `RecordingStageSink.record_comment`, nên trace không có bình luận và có thể sót tên người xem trong lời giảng.
- `CommentTriageEngine` thiếu hàm lấy mọi cụm câu hỏi; manager đọc `_clusters` (cần cả cụm đã trả lời cho báo cáo).

## Giới hạn
- Tắt uvicorn: WebSocket bị đóng trước nên client không nhận `SESSION_ENDED`, báo cáo vẫn xuất.
- Studio vào muộn không nhận lại hàng đợi mentor/log kiểm duyệt cũ. Stage vào muộn không nhận lại các bước bảng đã qua.
- REST chưa bật CORS: giao diện khác cổng phải proxy `/api`, `/media`. Chưa giới hạn số kết nối hay tần suất gọi.
- Báo cáo ghi cả cụm câu hỏi còn PENDING (lọc là việc của `export_session`).

## Test
- `python -m pytest backend/tests/test_ws_hub.py -q`: 34 passed, khoảng 5 giây, lặp 6 lần đều đạt.
- Chạy uvicorn thật tại máy với client websockets, adapter mock: START, 3 block có báo xong, tắt máy chủ, báo cáo đủ 4 tệp.
- `python scripts/gate.py`: FAIL, chỉ vì `distillation/tests/test_real_adapters.py` quá 180 giây (ngoài phạm vi, chưa tìm nguyên nhân; lúc đó có tiến trình chưng cất khác chạy). 24 tệp test còn lại PASS.
