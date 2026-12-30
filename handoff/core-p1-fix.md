# core-p1-fix

Trạng thái: READY_FOR_REVIEW

## Đã xong
- `backend/app/tools/math_tts_normalizer.py`: trừ sau lũy thừa/chỉ số/số chữ (`b^2-4ac` → "b bình phương trừ bốn a c"), số dính chữ (`4ac`), dấu phẩy thập phân (`3,5` → "ba phẩy năm"; `1, 2` và `1,2,3` giữ là liệt kê, `A(1,2)` giữ nguyên), đơn vị kg/mg/km/cm/mm/kW/kJ, cm²/mm²/km², `%`, véc tơ/góc/ngang (`\vec`, `\overrightarrow`, `\widehat`, `\overline`...), `\perp \parallel \angle \triangle \sim \cong`, thêm nhiều chữ Hy Lạp/hàm/ký hiệu Toán 9-10 và Lý, bỏ lệnh trang trí (`\displaystyle`, `\big`...). Lệnh lạ: bỏ tên, giữ nội dung. Sửa lỗi `\,x` (lệnh khoảng trắng dính chữ không khớp).
- `backend/app/core/comment_triage.py`: `normalize_for_shield` (NFKC, bỏ ký tự ẩn/Cf/Cc, đồng hình Cyrillic/Greek), gộp chữ bị tách bằng dấu hoặc khoảng trắng, nhiều "view" khớp mẫu; áp cho comment, tên hiển thị, vote; thêm mẫu `system:`/`assistant:`, `you are DAN`, `from now on`, `bây giờ bạn là`... ; văn bản chuẩn hóa cũng được gửi cho LLM. Bỏ `/` khỏi tập dấu tách (tránh chặn nhầm phân số `a/b`).
- Test: thêm vào `test_math_tts_normalizer.py` (21 ca + 3 test) và `test_prompt_injection_shield.py` (22 ca chặn, 6 tên, 14 câu bình thường không bị chặn).

## Quyết định và giả định
- `1,000,000` (nhiều nhóm 3 chữ số) đọc là số nguyên; `1,5` luôn là số thập phân theo quy ước VN.
- `\overline{v}` đọc "v ngang"; `\hat{A}` đọc "góc A".
- Gộp chữ cách nhau bằng khoảng trắng chỉ khi ≥3 chữ đơn liền nhau (giảm chặn nhầm).

## Lệnh test và kết quả thật
- `python -m pytest tests/test_math_tts_normalizer.py tests/test_prompt_injection_shield.py` (trong backend): 141 passed, 0.6s.
- `python scripts/gate.py`: GATE PASS (normalizer 61, shield 80, problem_bank 4, sympy 32).

## Việc tiếp theo
Người điều phối nghiệm thu. Chưa thử đối kháng thêm ngoài các biến thể đã liệt kê.
