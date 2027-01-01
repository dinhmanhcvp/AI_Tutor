# core-p4c: bộ đánh giá buổi live

## Phạm vi file (chỉ tệp mới)
`backend/evals/__init__.py`, `backend/evals/run_evals.py`, `backend/evals/scenarios.json`, `backend/tests/test_evals.py`, `handoff/core-p4c-evals.md`. Chỉ đọc phần còn lại. Spec: mục evals trong `MASTER_ARCHITECTURE.md` (grep `run_evals`). Mẫu cách làm: `distillation/evals/`.

## Việc cần làm
- Đúng 15 kịch bản và 4 chỉ số như spec. Nếu spec khác brief thì theo spec và ghi vào handoff.
- Chạy mã thật (`CommentTriageEngine`, `VerifierAgent`, `TutorPersonaAgent`, `build_harness`) với adapter mock và đồng hồ ảo; không chép lại logic, không so với kết quả ghi sẵn từ chính hệ thống. Đáp án mong đợi viết tay, có lý do một dòng cho mỗi kịch bản.
- Kịch bản phải có cả ca LLM xấu (nịnh, bịa số, lỗi) và ca dễ nhầm theo chiều ngược lại (câu hỏi lành không được chặn, đáp án đúng không được bác).
- In bảng kết quả từng kịch bản và từng chỉ số, thoát mã khác 0 khi dưới ngưỡng. Kịch bản nào hệ thống làm sai thì để nó FAIL và báo lại, không sửa đáp án cho khớp.
- Nói rõ trong kết quả: chạy với LLM giả nên đo cổng lọc, không đo chất lượng Gemini.

## Nghiệm thu
`python -m evals.run_evals` (trong `backend/`) dưới 30 giây. Test chứng minh bộ đánh giá phát hiện được lỗi: làm hỏng cố ý một cổng (monkeypatch) thì chỉ số tương ứng phải tụt.
