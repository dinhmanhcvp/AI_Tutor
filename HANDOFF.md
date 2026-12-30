# HANDOFF: trạng thái chung (người điều phối cập nhật)

Cập nhật: 2026-12-30. Quy trình ở `AGENTS.md`; chi tiết từng task ở `handoff/<task-id>.md`.

| Task | Trạng thái | Model | Ghi chú |
|---|---|---|---|
| core-p1 | ACCEPTED trừ phần đang vá | Gemini Carbon High | Sandbox qua thử đối kháng; normalizer và shield còn lỗ hổng |
| core-p1-fix | Vòng 1 ACCEPTED, vòng 2 DOING | gemini-4-carbon-medium | 141 test pass và qua thử đối kháng; vòng 2: số thập phân `{,}`, khoảng số, 4 nhóm lách theo ý nghĩa |
| core-p2 | DOING, nối tiếp | gemini-4-carbon-high | Opus dừng vì hết hạn mức; đã có clock, state_machine, tts base+mock, adapters/stage; chưa có test |
| distill-p1 | DOING | gemini-4-carbon-high | |
| distill-p2 | TODO, có brief | gemini-4-carbon-high | Chờ distill-p1 được nghiệm thu |
| distill-p3, distill-p4 | TODO | | Chưa có brief |
| core-p3, core-p4 | TODO | | Chỉ làm sau khi chưng cất xong |

## Điều cần biết
- Máy này: RTX 3050 Ti, 4 GB VRAM, không phải 12 GB như spec.
- Repo: https://github.com/dinhmanhcvp/AI_Tutor (công khai), nhánh `main`. Chỉ người điều phối commit, và chỉ commit phần đã nghiệm thu. `git diff` là phần chưa nghiệm thu.
- Hạn mức tuần của Claude Code đã dùng 92% lúc 19:36 ngày 30/12/2026, reset 03/01/2027. Người điều phối phải tiết kiệm: chạy gate và phép thử, không đọc cả file.
- Quyết định của chủ dự án (30/12/2026): làm xong chưng cất trước để AI có nghiệp vụ sư phạm tốt, sau đó mới làm giao diện và live thử. core-p2 đã chạy dở nên làm nốt.
- Chưng cất không huấn luyện lại model: nó tạo kho mẫu giảng, lỗi sai và cách đọc để đưa vào prompt. Cần video bài giảng thật mà dự án có quyền dùng; chủ dự án đã gửi 8 link YouTube (khoảng 7 giờ 20 phút, Vật lý THPT, cùng MỘT nguồn), danh sách ở `distillation/workspace/sources.local.csv` (ngoài git, chỉ có trên máy này). Chủ dự án xác nhận giáo viên đã đồng ý cho dùng (30/12/2026); nên giữ bản đồng ý bằng văn bản. Vẫn hỏi chủ dự án trước mỗi lần tải và trước khi gửi nội dung video tới API ngoài. Không ghi tên giáo viên vào repo.
- Ổ C chỉ còn 12 GB trống.
- Video thử `distillation/workspace/raw/l4oL90D7-ac.mp4` (chỉ có trên máy này): 94 phút, 1152x720, AV1. Webcam ở góc dưới phải, khoảng `960,430,1152,720`; thanh công cụ trên cùng `0,0,1152,85` cũng phải loại trừ. Trang đề CUỘN lên xuống, nên keyframe và `newly_written_latex` phải chịu được cuộn trang. Tên giáo viên và thương hiệu in ngay trên đề (watermark, chân trang, đầu mỗi câu), nên khử danh tính phải chạy cả trên chữ OCR.
- Máy không có `ffprobe`, chỉ có `ffmpeg`.
