# handoff core-p2-votes
Trạng thái: READY_FOR_REVIEW
Đã xong: `backend/app/core/comment_triage.py` (`parse_poll_vote` + helper `_parse_vote_tokens` và các regex `_PV_*`); `backend/tests/test_problem_bank_and_triage.py` (+2 test: 22 câu bầu, 18 câu không phải bầu; test cũ giữ nguyên).
Cách làm: tách token; đúng một chữ A-D (bỏ chữ trong biểu thức như x=5, "a" không dấu làm hạt "ạ"); bầu hợp lệ khi có cue (chọn/chốt/khoanh/vote/nghĩ/đáp án/phương án/theo em) ngay trước chữ, hoặc chữ đứng đầu câu mà phần đuôi chỉ là từ đệm. Trả None: hình học, người khác (bạn/ai/kìa/tên riêng viết hoa trước cue), giả định (nếu), hai lựa chọn khác nhau.
Giả định: các regex `_VOTE_PHRASE_PATTERNS` cũ không còn dùng (để nguyên, không xóa). Tên riêng viết thường (vd "an chọn a") chưa nhận ra là người khác.
Lệnh test: `python scripts/gate.py` -> GATE: PASS (test_problem_bank_and_triage 7 passed).
