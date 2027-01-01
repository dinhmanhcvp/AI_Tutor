# core-p3e: AI đáp bình luận như người thật

Yêu cầu của chủ dự án: "tương tác với comment như người thật, có thể bỏ lỡ nhưng đọc được thì phải xử lý trả lời, hoặc cmt không phù hợp thì bỏ qua".

## Hiện trạng
Bình luận chỉ được đáp ở `COMMENT_QA_WINDOW`. Lời chào, khen, kêu khó, báo mất tiếng (`CHITCHAT`) không bao giờ được đáp.

## Phạm vi file
Mới: `backend/app/core/chat_host.py`, `backend/tests/test_chat_host.py`, `handoff/core-p3e-human-chat.md`. Sửa: `core/comment_triage.py`, `core/stream_harness.py`, `core/session_factory.py`, `schemas/comment.py`, `agents/tutor_persona_agent.py`. Agent khác đang viết `backend/evals/` và `frontend/`: không đụng.

## Hành vi
1. Giữa hai khối lời giảng (không bao giờ cắt ngang câu đang nói), AI "liếc" khung chat: chọn tối đa 2 bình luận của khoảng 60 giây gần nhất. Không chọn thì coi như bỏ lỡ, được phép. Cũ quá thì bỏ.
2. **Bất biến: đã chọn thì phải có kết cục.** Mỗi bình luận đã chọn kết thúc bằng đúng một trong: đáp trên sóng, hẹn lịch sự và vào `mentor_queue`, hoặc hủy có lý do ghi log (Operator bỏ qua, hết buổi, kill-switch). Thẻ câu hỏi đã ghim lên màn hình thì phải được đáp rồi mới gỡ. Có bộ đếm đọc/đáp/hẹn/hủy trong `SessionSummary`.
3. Không phù hợp (troll, spam, tiêm lệnh, tục, chưa phân loại được): im lặng. Không nhắc tới, không nói "có bạn vừa...".
4. Loại xã giao nhận bằng luật, không gọi LLM: chào mới vào; cảm ơn, khen; kêu khó hoặc không hiểu; xin nói chậm, giảng lại; báo mất tiếng, mờ hình; hỏi "thầy là AI à"; xin tài liệu, hỏi lịch; "thầy ơi trả lời em với".
   - Chào: gộp 2 đến 3 tên một lần. Kêu khó/giảng lại: nhắc lại `key_point` của bước vừa giảng (nội dung đã kiểm chứng), không chỉ an ủi suông.
   - Hỏi có phải AI không: trả lời thật là trợ giảng AI.
   - Mất tiếng: báo studio, từ 3 người khác nhau trong 60 giây mới nói trên sóng.
   - Lịch, tài liệu: chỉ nói điều hệ thống biết chắc (có tổng kết sau buổi); còn lại vào `mentor_queue`. Không bịa giờ giấc, giá, lời hứa.
5. Câu hỏi về bước vừa giảng, đã có `verified_fact`: được đáp ngay ở nhịp nghỉ kế tiếp, không phải đợi cửa sổ hỏi đáp; đã đáp thì cửa sổ không đáp lại.
6. Trong `COUNTDOWN_POLL` và trước khi chốt: không để lộ đáp án dưới mọi hình thức. "B đúng không thầy" thì đáp kiểu "hết giờ mình chốt nhé", không xác nhận cũng không phủ nhận. Trong lúc đếm ngược chỉ chen khi còn ít nhất 15 giây.
7. Nhịp: cách nhau ít nhất 30 giây, mỗi lần dưới 12 giây, không quá 3 lần mỗi bài. Một người không được chọn lại trong 3 phút nếu còn người khác. Ưu tiên: câu hỏi về bài, kêu không hiểu, rồi mới xã giao.
8. Lời nói tự nhiên: mỗi loại ít nhất 4 mẫu, không lặp mẫu dùng gần đây, xưng hô thống nhất với lời giảng hiện có. Chỉ dùng `safe_username`; không có tên an toàn thì nói "có bạn". Không đọc nguyên văn bình luận thô.
9. Dấu hiệu học sinh có thể tự hại: không đọc tên hay nội dung trên sóng, đẩy ngay lên đầu `mentor_queue` với lý do `urgent_wellbeing` và sự kiện cho studio. Câu nói quá đời thường ("khó muốn chết", "chết em rồi") không tính.
10. `mentor_approval_required` bật: lời xã giao dựng sẵn vẫn phát, câu trả lời về toán thì chờ duyệt như cũ. Dừng được khi pause, skip, kill-switch, hết buổi. Không gây im lặng quá 3 giây, không tăng số lần gọi LLM quá 30 ở buổi mô phỏng.

## Nghiệm thu
Các probe chỉ chạy, không sửa (đặt `PYTHONUTF8=1 PYTHONPATH=backend`): `distillation/workspace/probe/real/probe_chaos_llm.py` in `ĐẠT 0`; `probe_p3b.py` in `ĐẠT 0`; `count_llm.py`. Test sẵn có không nới. Test mới phủ bất biến mục 2 bằng nhiều hạt giống ngẫu nhiên, và mục 3, 6, 9.
