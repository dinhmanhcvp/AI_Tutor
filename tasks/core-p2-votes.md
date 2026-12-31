# core-p2-votes: `parse_poll_vote` sót phiếu bầu thật

Phạm vi được sửa: chỉ hàm `parse_poll_vote` và các regex riêng của nó trong `backend/app/core/comment_triage.py`, cùng `backend/tests/test_problem_bank_and_triage.py`. Không sửa phần lọc từ tục, tên hay injection. Không đọc cả repo.

Vấn đề: bản vá core-p2 chặn đúng câu phủ định và câu hỏi, nhưng bắt khớp nguyên câu nên sót 17/25 câu bầu bình thường. Sót: "câu này em chọn C ạ", "bài này đáp án B", "e chọn b", "mình chọn A nha mọi người", "chọn B ạ vì x=5", "B nha các bạn", "em nghĩ đáp án là C", "đáp án: C", "C 100%", "B đi thầy".

Cần có:
1. Nhận câu bầu tự nhiên có phần dẫn và phần đuôi thông thường, theo quy tắc tổng quát, không liệt kê từng câu mẫu.
2. Vẫn trả None cho: phủ định, câu hỏi, câu nhắc từ hai lựa chọn khác nhau trở lên, câu nói về lựa chọn của người khác ("bạn An chọn A kìa", "ai chọn A vậy"), và chữ A/B/C/D trong hình học ("tam giác ABC", "điểm A nằm trên đường tròn"). Đếm nhầm tệ hơn bỏ sót.
3. Test hồi quy cho cả hai phía, tự nghĩ thêm ít nhất 10 câu mỗi phía ngoài các câu trên. Không xóa hay nới test đang có.

Nghiệm thu: `python scripts/gate.py` PASS.
