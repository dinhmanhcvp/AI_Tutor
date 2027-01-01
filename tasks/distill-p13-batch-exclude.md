# distill-p13-batch-exclude: `batch` nhận vùng bảng và vùng che

## Vì sao
`batch` chưa nhận `--roi`/`--exclude`, nên webcam và logo (có tên giáo viên) bị gửi đi OCR khi chạy nhiều video.

## Phạm vi file
`distillation/cli.py` (chỉ hàm `batch`), `distillation/tests/test_cli_e2e.py`, `distillation/README.md` (mục `batch`), `handoff/distill-p13-batch-exclude.md`. Không đụng file khác.

## Việc cần làm
- Hai cột CSV tùy chọn: `roi` (một vùng `x1,y1,x2,y2`) và `exclude` (nhiều vùng, ngăn bằng `;`). Ô có dấu phẩy nên phải đặt trong ngoặc kép; nêu ví dụ trong README.
- Dùng lại `_box` và `_check_inputs`, không viết bộ đọc mới.
- Cột nào trống hoặc không có thì giữ giá trị của `known.roi_config` (từng cột riêng, không xóa cột kia); không có `known` thì như cũ.
- Vùng sai: chỉ dòng đó HỎNG, lô vẫn chạy tiếp, và video đó không được chạy khi thiếu vùng che.
- Dòng CSV thừa ô (quên ngoặc kép, `DictReader` gom vào khóa `None`): dòng đó HỎNG với thông báo nhắc đặt ngoặc kép. Không được âm thầm chạy với vùng sai.

## Nghiệm thu
- Test cho: hai vùng che tới đúng `roi_config`; cột trống giữ vùng cũ; vùng sai và quên ngoặc kép chỉ hỏng dòng đó, không gọi pipeline; CSV ba cột cũ vẫn chạy.
- Test sẵn có không bị nới. Chạy `python -m pytest distillation/tests/test_cli_e2e.py -q`, ghi kết quả thật vào handoff. Không cần chạy gate, người điều phối chạy.
