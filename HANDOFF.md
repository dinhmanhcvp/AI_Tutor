# HANDOFF: trạng thái chung (người điều phối cập nhật)

Cập nhật: 2026-12-30. Quy trình ở `AGENTS.md`; chi tiết từng task ở `handoff/<task-id>.md`.

| Task | Trạng thái | Model | Ghi chú |
|---|---|---|---|
| core-p1 | ACCEPTED trừ phần đang vá | Gemini Carbon High | Sandbox qua thử đối kháng; normalizer và shield còn lỗ hổng |
| core-p1-fix | Vòng 1 ACCEPTED, vòng 2 DOING | gemini-4-carbon-medium | 141 test pass và qua thử đối kháng; vòng 2: số thập phân `{,}`, khoảng số, 4 nhóm lách theo ý nghĩa |
| core-p2 | DOING, nối tiếp | gemini-4-carbon-high | Opus dừng vì hết hạn mức; đã có clock, state_machine, tts base+mock, adapters/stage; chưa có test |
| distill-p1 | DOING | gemini-4-carbon-high | |
| distill-p2, distill-p3, core-p3, core-p4, distill-p4 | TODO | | theo thứ tự này; chưa có brief |

## Điều cần biết
- Máy này: RTX 3050 Ti, 4 GB VRAM, không phải 12 GB như spec.
- Repo: https://github.com/dinhmanhcvp/AI_Tutor (công khai), nhánh `main`. Chỉ người điều phối commit, và chỉ commit phần đã nghiệm thu. `git diff` là phần chưa nghiệm thu.
- Hạn mức tuần của Claude Code đã dùng 92% lúc 19:36 ngày 30/12/2026, reset 03/01/2027. Người điều phối phải tiết kiệm: chạy gate và phép thử, không đọc cả file.
