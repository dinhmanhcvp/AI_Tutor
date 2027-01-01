# core-p3b: máy chủ FastAPI + WebSocket

## Phạm vi file (chỉ tệp mới)
`backend/app/main.py`, `backend/app/core/session_manager.py`, `backend/app/core/diagnostic.py`, `backend/app/adapters/stage/websocket_stage.py`, `backend/tests/test_ws_hub.py`, `handoff/core-p3b-ws-hub.md`. Chỉ đọc phần còn lại (`session_factory.build_harness`, `adapters/factory.py`, `core/report_generator.py`, `core/audio_choreographer.py`). Agent khác đang sửa `stream_harness.py`, `comment_triage.py`, agents: cần đổi gì ở đó thì ghi handoff. FastAPI, uvicorn, websockets đã cài; không cài thêm. Chưa làm giao diện.

## Việc cần làm
- `WebSocketStage(BaseStageSink)`: phát `WSMessage` tới mọi client `/stage` và `/studio`. Mỗi client một hàng đợi có giới hạn và một tác vụ gửi riêng: client chậm hay treo không được làm trễ buổi phát (đầy thì bỏ telemetry/poll trước, không bỏ `TIMELINE_BLOCK`; vẫn đầy thì ngắt client đó). Client vào giữa buổi nhận ảnh chụp trạng thái (FSM, block đang phát, poll).
- `BLOCK_PLAYBACK_FINISHED` chỉ nhận từ `/ws/stage`, chỉ tính cho block đang phát, và chỉ từ MỘT stage chính (client đầu tiên; nó rời thì client kế tiếp thay). Watchdog có sẵn lo khi không có stage nào.
- `/ws/studio`: bắt buộc `STUDIO_TOKEN`. Gửi token trong tin nhắn đầu tiên, không để trên URL; so bằng `hmac.compare_digest`; token trống nghĩa là studio tắt hẳn. Có hạn chờ xác thực. Trước khi xác thực không lộ dữ liệu nào. `/ws/stage` không được nhận sự kiện chứa bình luận thô: `MENTOR_QUEUE_UPDATED`, `MODERATION_LOG_ADDED`, `TRIAGE_QUEUE_UPDATED`, `TELEMETRY_UPDATED` chỉ tới studio.
- Kiểm `Origin` cho cả hai WebSocket (chỉ localhost và danh sách cho phép). Tin nhắn quá lớn, JSON hỏng, lệnh lạ: trả lỗi ngắn, không sập, không lộ stack trace.
- `SessionManager`: một phiên một lúc; `START` chọn đề, chế độ, nguồn chat từ thiết lập; từ chối khi có đề `verified: false`. Bọc stage bằng `RecordingStageSink`, kết thúc thì gọi `export_session`, kể cả khi phiên lỗi. Phiên sập phải báo studio, không im lặng. Tắt máy chủ giữa buổi: dừng gọn, vẫn xuất báo cáo.
- REST: `GET /health`; `/media/tts` (tệp tĩnh, chỉ thư mục đó); `GET /api/check/{problem_id}` trả 3 câu chẩn đoán KHÔNG kèm đáp án đúng; `POST /api/check/{problem_id}` chấm bằng logic xác định (không LLM), trả lỗi tư duy của câu sai. Dùng `diagnostic_questions` trong `PreVerifiedProblem`; đề chưa đủ 3 câu thì trả 404 kèm lý do, không bịa.
- Chạy: `uvicorn app.main:app`, mặc định chỉ nghe 127.0.0.1.

## Nghiệm thu
Test bằng `TestClient`, mock adapter, không mạng, không `sleep` thật. Có test: client treo không làm trễ client khác; sai token; stage không thấy bình luận thô; hai stage cùng báo xong; `GET /api/check` không lộ đáp án; xuất báo cáo khi phiên lỗi. `python -m pytest backend/tests/test_ws_hub.py -q` PASS.
