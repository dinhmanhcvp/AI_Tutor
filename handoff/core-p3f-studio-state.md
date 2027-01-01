# core-p3f-studio-state

Trạng thái: READY_FOR_REVIEW

## Đã xong (mục 1 đến 7)
`backend/app/{main.py, schemas/ws_events.py, adapters/stage/websocket_stage.py, core/session_manager.py, core/stream_harness.py, agents/tutor_persona_agent.py}`, `backend/tests/{test_studio_state.py, test_ws_hub.py}`, `frontend/lib/{stage,player,studio}.ts` và test, `frontend/app/stage/{Stage.tsx, stage.css, useStage.ts}`, `frontend/app/studio/{Studio.tsx, useStudio.ts}`.

## Đổi trong giao thức
- `OPERATOR_COMMAND`: thêm `request_id`, `problem_ids`, `stream_mode`. Có `request_id` thì người gửi nhận `COMMAND_RESULT {request_id, ok, reason?}` (không kèm `ERROR`); không có thì như cũ.
- `APPROVE/SKIP/PRIORITIZE_CLUSTER` với mã câu không còn: nay bị từ chối (trước đây im lặng).
- `STUDIO_SNAPSHOT`: gửi sau xác thực, sau phần phát lại trạng thái.
- `STAGE_SNAPSHOT {actions}`: đề, các bước, đáp án đã lộ; gửi trước `POLL_UPDATED` và khối đang phát. Bỏ `sessionStorage` ở `/stage`.
- `PLAYBACK_STOPPED {block_id}`: khi bỏ qua đoạn.
- `GET /api/problems` (Bearer); `GET /api/c/{số}` chuyển hướng 307 tới `/check` (số là vị trí trong ngân hàng, từ 1).
- `board_show_conversion_cta.args.short_url` = `PUBLIC_WEB_URL` (bỏ `https://`) + `/c/N` (Next chuyển tiếp tới `/api/c/N`).

## Quyết định
- Đường dẫn ngắn đặt dưới `/api` vì proxy sẵn có chuyển được; muốn `/c/N` phải thêm rewrite ở `next.config.ts` (ngoài phạm vi).
- `short_url` được thêm vào `args` trong agent vì `tools/whiteboard_tools.py` ngoài phạm vi.
- `test_ws_hub.py`: hai test thêm bước đọc `STUDIO_SNAPSHOT`. Test "reload giữ bảng bằng sessionStorage" được thay bằng test `STAGE_SNAPSHOT`.

## Giới hạn
- Nhiều studio cùng mở: tạm dừng, chế độ duyệt, quyết định câu hỏi của máy này không đẩy sang máy kia cho đến khi nối lại.
- Số trong đường dẫn ngắn đổi nếu sắp lại ngân hàng đề.
- Câu "Ưu tiên" hiện là "Đã duyệt" với studio vào muộn.
- Chưa thử trong OBS, chưa nghe giọng thật. Bỏ qua đoạn cắt tiếng mới có test tự động, chưa bấm trên trình duyệt.

## Lệnh test và kết quả
- `pytest backend/tests`: 491 passed. `run_evals`: xem dưới.
- `npm run typecheck`, `npm run build` đạt; `npm test` 35/35.
- `probe_p3b`, `probe_p3e`, `probe_chaos_llm`: ĐẠT 0.
- Máy chủ thật, adapter mock: đăng nhập, chọn 2/5 đề, bắt đầu, tải lại `/stage` giữa chừng còn đề, studio vào muộn, từ chối hiện cạnh nút, màn CTA có đường dẫn, `/api/c/2` trả 307 qua proxy. Đã tắt máy chủ.
