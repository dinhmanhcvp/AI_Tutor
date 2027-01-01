# core-p3a
Trạng thái: READY_FOR_REVIEW

Đã xong (mục 1-8): core/session_factory.py (mới), core/comment_triage.py, core/stream_harness.py, core/state_machine.py,
agents/verifier_agent.py, agents/tutor_persona_agent.py, tools/distilled_knowledge.py, run_simulation.py, tests/test_knowledge_qa.py (mới).
Mục 9-12 và 2 lỗi sót (a, b): xong, cùng các file trên.
Đang dở: không.

Quyết định / giả định:
- Câu kiểm đáp án chỉ nhận khi CẢ câu khớp mẫu; câu hỏi đưa vào prompt được dựng lại từ phần đã phân tích. "{1,5}" mơ hồ nên không chấm.
- Chấm tập nghiệm chỉ khi bước cuối có dạng `... == FiniteSet(...)` và cùng biến; còn lại chuyển mentor.
- mentor_approval_required bật: không tự phát lời giải ngoài đề (không có chỗ duyệt), chuyển mentor.
- Câu ngoài đề không còn bị đối chiếu với đề đang phát, không dùng gợi ý lỗi sai.
- Lời hẹn lịch sự phát cả khi allow_off_topic_solve tắt, tối đa 1 lần mỗi bài, tính vào 2 chỗ.
- reviewed_theory.json: phần `problems` KHÔNG nạp vào đề phát sóng.

Giới hạn:
- Khối dự phòng khi TTS hỏng hẳn (audio_choreographer.py, ngoài phạm vi) vẫn chuẩn hóa không có từ điển chưng cất.
- Factory gán `tts._normalizer` (thuộc tính riêng của BaseTTSAdapter, adapters ngoài phạm vi).
- "x = 5 đúng không" khi tập nghiệm là {1;5} bị chấm "còn thiếu nghiệm" (theo yêu cầu đúng cả tập).
- Câu ngoài đề đến sau cửa sổ hỏi đáp của bài cuối không được phát.
- Intro/outro có bản chữa đề; lời CTA và chuyển câu vẫn dùng chữ "bẫy".

Test thật: `python -m pytest backend/tests -q` → 372 passed. `python backend/run_simulation.py` → 2/2 bài, sạch.
Chưa chạy: scripts/gate.py (tránh đụng distillation đang chạy nền).
Việc tiếp theo: người điều phối nghiệm thu.

## Mục 9-12 và (a), (b)
- LLM sinh lời: hạn 8 s, mọi lỗi (trừ CancelledError) phát verified_fact. Cụm lỗi chấm/dựng khối bị bỏ riêng.
- Chặn số mới: số trong câu LLM phải có trong verified_fact / đề / phương án / bước giải. Chặn thừa (ví dụ "hai vế" khi nguồn không có số 2) chỉ làm rơi về câu dự phòng. "một"/"không" chỉ tính là số trong ngữ cảnh toán.
- llm_unavailable: vào mentor_queue, không moderation_log, không lên sóng.
- Phân loại: 4 song song, hạn chung 3 s/batch. Giới hạn: batch kế tiếp vẫn chờ batch này xong (tối đa 3 s), phiếu gửi đúng lúc khóa bình chọn có thể mất.
- "vô nghiệm" / "{}" chấm với `== EmptySet` hoặc `FiniteSet`; "x khác 5" chuyển mentor.
- Test mới nhất: backend/tests 372 passed; probe_p3a_core.py ĐẠT 1 (chỉ "phiếu em ra a", được phép trượt).
