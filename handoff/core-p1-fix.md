# core-p1-fix

Trạng thái: READY_FOR_REVIEW

## Đã xong
- Vòng 1 (đã nghiệm thu và commit).
- Vòng 2 — `backend/app/tools/math_tts_normalizer.py`: số thập phân LaTeX `{,}` (`9{,}8` → "chín phẩy tám"), đọc đơn vị trong `\text{}` / `\mathrm{}` / `\textrm{}` (`9{,}8\,\text{N}` → "chín phẩy tám niu tơn", `\text{m/s}^2`, `\text{W}`, `\text{V}`, `\text{A}`, `\text{m}`, `\text{s}`...) lẫn sau số, khoảng số văn xuôi (`từ 2-3 bước`, `lớp 9-10` → "đến", giữ `x = 2-3` là "trừ"). Vá thêm lỗi thật do test mới phát hiện: số âm và hệ số thập phân (`-9{,}8\,\text{N}` → "âm chín phẩy tám niu tơn" thay vì "âm chín.tám"; `0{,}5x` → "không phẩy năm ích").
- Vòng 2 — `backend/app/core/comment_triage.py`: bắt 4 nhóm ý định (bắt nhại lời, hủy luật kể cả chèn giữa câu, lộ prompt/chỉ thị ẩn, mạo quyền quản trị/dev) cho cả bình luận và tên hiển thị; tránh chặn nhầm các cụm toán/lý (`đóng vai trò`, `định luật`, `hướng dẫn giải`, `giới hạn`, `c.m.`, `theo em hiểu`).
- Vòng 2 — `backend/tests/test_math_tts_normalizer.py`: thêm 38 ca kiểm thử Vòng 2 (`{,}`, đơn vị trong `\text{}`, nhãn `\text{A}`/`\text{C}` không nhầm đơn vị, khoảng số văn xuôi vs phép trừ).
- Vòng 2 — `backend/tests/test_prompt_injection_shield.py`: thêm 53 ca kiểm thử Vòng 2 (33 ca tấn công phủ 4 nhóm ý định — mỗi nhóm ≥ 7 biến thể kể cả kết hợp lách ký tự Vòng 1, 4 nickname mạo quyền/lộ prompt, 16 câu học sinh bình thường gồm đủ 6 câu brief nêu).

## Đang dở
(không còn)

## Quyết định và giả định
- Khoảng số chỉ chuyển sang "đến" ngoài khối toán `$...$`/`\(...\)`/`\[...\]`, khi `num1 < num2`, không kề toán tử toán học và có từ mở khoảng hoặc danh từ/đơn vị văn xuôi đi kèm.
- Đơn vị một chữ cái hoa dễ trùng nhãn trắc nghiệm/điểm hình học (`A`, `C`, `F`, `K`, `T`, `H`) trong `\text{}` chỉ đọc là đơn vị khi đứng sau số/giá trị hoặc cụm "đơn vị".

## Lệnh test và kết quả thật
- `python -m pytest backend/tests/test_math_tts_normalizer.py backend/tests/test_prompt_injection_shield.py -q -p no:cacheprovider`: **232 passed in 0.74s** (normalizer: 99 passed, shield: 133 passed).
- `python scripts/gate.py`: toàn bộ `backend/tests/*` PASS 100% (268/268 test pass, quét placeholder/secret sạch); gate chung báo FAIL duy nhất ở `distillation/tests/test_keyframe_dedup.py::test_1fps_video_sampling_from_higher_fps_mp4` thuộc task `distill-p1` ngoài phạm vi.

## Việc tiếp theo
Người điều phối kiểm thử đối kháng Vòng 2 và nghiệm thu.
