# distill-p12-pron-consistency: cách đọc phải nói đúng công thức đó

## Lỗi (đo thật 01/01/2027)
Cặp sau qua được Stage 4: `\frac{a_1}{a_2} = \frac{m_2}{m_1} \cdot \frac{1}{2} = \frac{1}{2} \cdot \frac{1}{2} = \frac{1}{4}` với "A2 là 4 lần A1". Thầy có nói câu đó, công thức có trên bảng, nhưng câu không đọc công thức ấy. Giọng đọc sẽ đọc sai.

## Phạm vi file
- `distillation/stages/s4_extract_pedagogy.py`, `distillation/tests/test_extract_pedagogy.py`, `handoff/distill-p12-pron-consistency.md`. Không đụng file khác.

## Việc cần làm
Trong `add_pronunciation`, thêm điều kiện: dãy biến và số (theo thứ tự) lấy từ `latex_pattern` phải trùng dãy biến và số lấy từ `spoken_vi` đã qua `_spoken_norm`. Bỏ qua lệnh LaTeX (`\frac`, `\cdot`, `\text{...}`, `\Rightarrow`...), phép toán và dấu ngoặc; chỉ số dưới và số mũ là số thì tính như số. Lệnh chữ Hy Lạp: so với tên đọc (`\Delta` "đen ta", `\alpha` "an pha", `\omega` "ô mê ga"...), lệnh nào không biết thì loại. Không khớp thì loại với lý do riêng. "bình phương" là số 2, "lập phương" là số 3, "căn bậc hai" của `\sqrt` không được làm lệch.
Ưu tiên ngắn gọn: thà loại nhầm còn hơn nhận sai.

## Nghiệm thu
- Khớp: `a_1 = \frac{F}{m_1}` với "a một bằng F chia m một"; `v^2` với "v bình phương"; `a_2 = 4a_1` với "a hai bằng bốn lần a một".
- Loại: cặp ở mục Lỗi; `a_1` với "a hai"; `a_2 = 4a_1` với "a một bằng bốn lần a hai"; `\alpha` với "a".
- Test sẵn có không bị nới. `python scripts/gate.py` PASS, ghi kết quả thật vào handoff. Agent khác đang sửa `cli.py`: test của họ đỏ tạm thời thì ghi lại, không sửa hộ.
