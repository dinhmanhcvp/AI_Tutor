# distill-p7-rate-limit: giữ nhịp gọi Gemini theo RPM

## Lỗi
`GeminiClient._post` không giữ nhịp, khi gặp 429 chỉ chờ 1, 2, 4 giây rồi làm hỏng cả job. Gói đang dùng giới hạn 15 lần/phút và 500 lần/ngày cho MỖI model, tính theo cửa sổ một phút.

## Phạm vi file
- `distillation/adapters/llm/structured_llm.py`, `distillation/config.py`, `.env.example`
- Nơi dựng `GeminiClient` (chỉ để truyền cấu hình)
- `distillation/tests/test_real_adapters.py`, `handoff/distill-p7-rate-limit.md`
- KHÔNG đụng `s1_asr_prosody.py`, `test_ingest_asr.py` (agent khác đang sửa), `.env`.

## Việc cần làm
- Cấu hình `EXTERNAL_CALLS_PER_MINUTE` (số nguyên >= 1, mặc định 10). Trước MỖI lần gửi, kể cả thử lại, chờ đủ `60 / giá trị` giây kể từ lần gửi trước của CÙNG model. Trạng thái nằm trong `ExternalUsage` để dùng chung cho cả lô và mọi client; model khác nhau không chờ nhau.
- 429 không có `retry-after` hợp lệ: chờ ít nhất 60 giây rồi mới thử lại. 5xx và lỗi mạng giữ backoff cũ. `retry-after` vẫn được tôn trọng, trần cũ giữ nguyên.
- Dùng đồng hồ đơn điệu và `sleep` tiêm được; test không ngủ thật. Trần số lần gọi, không lộ khóa: giữ nguyên.

## Nghiệm thu
- Test: nhịp giữa hai lần gọi cùng model; hai client cùng model chung `usage`; hai model khác nhau không chờ; lần thử lại cũng giữ nhịp; 429 không header chờ 60 giây; đã trôi đủ thời gian thì không chờ.
- `python -m pytest distillation/tests/test_real_adapters.py -q` và `python scripts/gate.py` PASS, ghi kết quả thật vào handoff.
