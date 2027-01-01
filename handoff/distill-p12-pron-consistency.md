# distill-p12-pron-consistency
Trạng thái: READY_FOR_REVIEW (gate đỏ do test thời gian ngoài phạm vi)

## Đã xong
- `s4_extract_pedagogy.py`: `_latex_tokens`, `_spoken_tokens`; `add_pronunciation` loại với lý do riêng "spoken_vi does not read the variables and numbers of latex_pattern" khi dãy biến/số (theo thứ tự) không trùng. Chữ Hy Lạp so theo tên đọc, lệnh lạ bị bỏ, `\text{}` bỏ, "bình phương"=2, "lập phương"=3, "căn (bậc hai/ba)" bỏ.
- `test_extract_pedagogy.py`: thêm 10 ca tham số (5 khớp, 5 loại đúng theo nghiệm thu) + 1 ca qua stage. Ba ca cũ `test_pronunciation_matches_after_normalising_both_sides` dùng chung một latex với câu đọc không ứng với nó ("hai ép bằng em một" vs `a_1 = \frac{F}{m_1}`): KHÔNG nới, chỉ cho mỗi ca công thức đúng với câu đọc (thêm tham số `latex` cho `_spoken_chunks`).

## Test
- `pytest distillation/tests/test_extract_pedagogy.py`: 43 passed (~4 s).
- `python scripts/gate.py`: FAIL, chỉ 1 test: `test_keyframe_dedup.py::test_ssim_float32_under_80ms...` đo 0,084 s (ngưỡng 0,08; lần chạy trước 0,12 khi máy tải nặng). Test nhạy tải máy, không đụng code của task này; mọi file khác PASS. Người điều phối chạy lại gate khi máy rảnh.

## Giới hạn
- Số ghép kiểu "hai mươi" vẫn chưa khớp "20" (chỉ sót). Chữ thường trong lời ("em", "ba", "năm") bị tính là biến/số: thà loại nhầm.

## Sửa lần 2
- _latex_tokens trả None (loại) khi: lệnh ngoài danh sách trắng và bảng Hy Lạp; \text/\mathrm/\mathbf không phải đúng 1 chữ cái (1 chữ cái tính như chữ thường); công thức không có biến/số. Ngoại lệ duy nhất: pattern chỉ là MỘT lệnh trắng như `\sqrt` (test cũ đòi nhận `\sqrt` với "căn").
- Thêm 9 ca test (v=\psi t, \text{F}=m, \text{Sai}, =, \checkmark, \xi...).
- pytest test_extract_pedagogy.py: 52 passed (2,9 s). Không chạy gate theo yêu cầu.
