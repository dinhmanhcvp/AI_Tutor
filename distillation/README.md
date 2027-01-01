# Chưng cất bài giảng (hướng dẫn vận hành)

Biến video bài giảng thành tài sản sư phạm cho gia sư. Chạy mọi lệnh từ thư mục gốc dự án.
Trên Windows nên đặt `PYTHONUTF8=1`.

## Cài đặt
```
pip install pydantic pydantic-settings sympy httpx chromadb typer rich opencv-python numpy faster-whisper
```
Đây là nhóm `distillation` trong `pyproject.toml` cùng các thư viện lõi cần dùng. Cần `ffmpeg` trong PATH (hoặc đặt `FFMPEG_BINARY`).

## Chế độ mock và chế độ thật
| | Mock (mặc định, hoặc `--mock`) | Thật |
|---|---|---|
| Lời giảng | văn bản giả | `ASR_PROVIDER=faster_whisper`, chạy tại máy (lần đầu tải model) |
| Đọc bảng | văn bản giả | `OCR_PROVIDER=vision_llm`, `VISION_OCR_MODEL`, `VISION_OCR_API_KEY` |
| LLM | luật cố định | `LLM_PROVIDER=gemini`, `LLM_MODEL`, `LLM_API_KEY` |

Mock chỉ để thử luồng: nội dung **không phản ánh video**. `export-to-tutor` từ chối job mock trừ khi thêm `--allow-mock`.
Không bao giờ dùng `--allow-mock` để xuất vào kho thật.

**Quyền gửi dữ liệu:** adapter thật gửi **ảnh bảng và lời giảng ra ngoài** (Google Gemini). Chỉ bật
`ALLOW_EXTERNAL_UPLOAD=true` khi giáo viên và chủ dự án đã cho phép. Chưa bật thì chương trình dừng trước khi chạy.
`MAX_EXTERNAL_CALLS_PER_RUN` (mặc định 500) giới hạn số lần gọi, tính cả thử lại, chung cho cả lô `batch`.
Adapter thật mới được kiểm bằng giả lập HTTP, chưa gọi Gemini thật: hãy thử một đoạn ngắn trước.

## Cấu hình (`.env` ở thư mục gốc, xem `.env.example`)
```
FORBIDDEN_TERMS=["Họ Tên Đầy Đủ Của Giáo Viên", "Tên Thương Hiệu"]
```
Khai **tên đầy đủ** (và thương hiệu, tên kênh, mỗi cách viết một mục). Từ ngắn dưới 6 chữ cái chỉ khớp khi đứng
riêng, và tên gọi một chữ dễ trùng từ thường. Đổi danh sách thì chạy lại video trước khi xuất.
Để trống thì tên không bị xoá.

## Lệnh
```
python -m distillation.cli run --video bai.mp4 --teacher-id src_01 --subject math \
    [--roi x1,y1,x2,y2] [--exclude x1,y1,x2,y2]... [--chat chat.json] [--mock]
python -m distillation.cli batch --manifest danh_sach.csv [--mock]
python -m distillation.cli status
python -m distillation.cli review-pending --job-id <job>
python -m distillation.cli review-quarantine --job-id <job>
python -m distillation.cli export-to-tutor [--out THƯ_MỤC] [--min-sources N] [--allow-mock]
```
- `teacher-id` là mã ẩn danh `src_NN`, không ghi tên thật.
- `batch`: CSV có tiêu đề `video,teacher_id,subject`; đường dẫn video tính từ thư mục chứa CSV. Một video hỏng
  không dừng cả lô.
  Hai cột tùy chọn: `roi` (một vùng) và `exclude` (nhiều vùng, ngăn bằng `;`). Vùng có dấu phẩy nên **phải đặt
  trong ngoặc kép**. Ô trống thì giữ vùng đã dùng lần trước cho video đó.
  Có cột tên khác thì cả lô bị từ chối. Ví dụ:
  ```
  video,teacher_id,subject,roi,exclude
  bai.mp4,src_01,physics,"0,85,960,720","960,430,1152,720;0,0,1152,85"
  ```
- `export-to-tutor`: mặc định xuất vào `backend/data/distilled`, cần ít nhất 3 nguồn (`--min-sources` để đổi).

## ROI
Toạ độ pixel trên khung hình gốc. `--roi` là vùng bảng; `--exclude` (lặp được) che webcam, thanh công cụ,
logo, watermark. Ảnh đã che là ảnh được gửi đi đọc, nên hãy che mọi chỗ có tên hay khuôn mặt.
Mở thử một khung hình và vài ảnh trong `distillation/workspace/frames` để kiểm tra.

## Duyệt nội dung lý thuyết chờ duyệt
Lỗi sai và bài tập **lý thuyết** đã sạch danh tính nhưng SymPy không tự kiểm chứng được (chuỗi kiểm rỗng,
không phải phép so sánh, hoặc mệnh đề hiển nhiên đúng) không tự vào kho mà được giữ riêng ở
`distillation/workspace/review/<job>_pending.json`. Xem số mục đang chờ bằng `status`, rồi duyệt tương tác:
```
python -m distillation.cli review-pending --job-id <job>
```
Với mỗi mục, chọn `d` (duyệt), `b` (bỏ), `s` (để sau) hoặc `t` (thoát). Quyết định được lưu ngay sau từng mục
vào `distillation/workspace/review/decisions.json` theo mã băm nội dung (hai job trùng nội dung chỉ hỏi một lần;
nội dung đổi dù một chữ sẽ phải duyệt lại). Khi chạy `export-to-tutor`, chỉ các mục đã duyệt mới được xuất ra tệp
riêng `reviewed_theory.json` (`human_approved: true`, cờ kiểm chứng SymPy giữ `false`), không trộn vào
`misconception_graph.json` hay `isomorphic_problems.json`.

## Mục bị cách ly
Mục sai toán, lộ tên, số điện thoại hay quảng cáo không được xuất. Xem bằng `review-quarantine`
(hoặc `distillation/workspace/quarantine/<job>_rejected.json`), đọc lý do. Lệnh này chỉ đọc: không có cách
duyệt tay cho qua. Nếu do cấu hình (ví dụ thiếu từ cấm) thì sửa rồi chạy lại video.

## Bị ngắt giữa chừng
Chạy lại đúng lệnh cũ, **kèm đúng `--roi`, `--exclude`, `--chat`**: stage đã xong được bỏ qua, đổi tham số,
provider hay model thì stage liên quan chạy lại. Đọc bảng (OCR) chưa lưu từng ảnh: hỏng giữa stage đó thì
gọi lại từ đầu stage.

## Máy 4 GB VRAM
Mặc định `ASR_MODEL_SIZE=small`, `ASR_COMPUTE_TYPE=int8_float16`. Nếu hết bộ nhớ: `ASR_DEVICE=cpu`,
`ASR_COMPUTE_TYPE=int8` (chậm hơn). OCR và LLM chạy từ xa, không tốn VRAM. Chạy từng video một.

## Đánh giá chất lượng
```
python distillation/evals/run_distill_evals.py
```
10 đoạn tự viết, đo 4 chỉ số của spec 6.3, mã thoát 1 khi không đạt. Đây là phép thử các cổng lọc
(lời giảng và câu trả lời của model được dựng sẵn), **không** đo chất lượng của model thật.
