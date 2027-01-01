# PROJECT CONTEXT: AI LIVESTREAM TUTOR & LECTURE DISTILLATION SYSTEM

> **Hướng dẫn cho AI Coding Agent:** Đọc file này trước khi tạo, sửa hoặc review bất kỳ mã nguồn nào. Chi tiết đặc tả từng module nằm trong hai tài liệu tham chiếu:
> - `MASTER_ARCHITECTURE.md` — Đặc tả đầy đủ hệ thống phát sóng & điều phối (`backend/` + `frontend/`).
> - `DISTILLATION_PIPELINE_SPEC.md` — Đặc tả pipeline chưng cất tri thức từ video bài giảng thật (`distillation/`).

---

## 1. Tầm nhìn sản phẩm & Chiến lược
- **Mục tiêu cốt lõi:** Xây dựng **AI Livestream Tutor** phát sóng trực tiếp trên YouTube/Facebook Live (qua OBS Browser Source) cho học sinh phổ thông Việt Nam (trọng tâm ban đầu: Toán 9–10 ôn thi vào 10 & Vật lý — các môn STEM có thể kiểm chứng toán học tuyệt đối).
- **Chiến lược sản phẩm:**
  - Đi theo hướng **Software-first, AIoT-later** và **Human-in-the-Loop (Hybrid)**.
  - Livestream là mũi khoan kéo phễu và chứng minh năng lực công khai (tận dụng độ trễ tự nhiên 5–15 giây của RTMP/HLS để chạy kiểm chứng toán học và render hình ảnh mượt).
  - Format chủ lực: **Săn bẫy đề thi (`TRAP_HUNT`)** — chiếu đề bẫy, đếm ngược 45–60 giây gom vote `A/B/C/D` từ bình luận, bóc tách tỷ lệ mắc bẫy, giảng từng bước đồng bộ trên bảng trắng, trả lời cụm câu hỏi khán giả, và điều hướng quét QR sang bài test 3 câu (`/check`) để chuyển đổi sang gia sư AI kèm 1:1.
  - Dữ liệu bài giảng thật của nhiều giáo viên livestream được chưng cất qua `distillation/` thành văn phong tự nhiên, bản đồ lỗi sai và từ điển phát âm Toán/Lý tiếng Việt.

---

## 2. Cấu trúc Monorepo & Ranh giới Module

```text
ai-live-tutor/
├── CONTEXT.md                        # File ngữ cảnh gốc này (cập nhật mục 8 sau mỗi Phase)
├── MASTER_ARCHITECTURE.md            # Spec chi tiết cho backend/ và frontend/
├── DISTILLATION_PIPELINE_SPEC.md     # Spec chi tiết cho distillation/
├── backend/                          # FastAPI + WebSocket Hub + Agent Harness (Python 3.11+)
│   ├── app/
│   │   ├── schemas/                  # Pydantic v2 models (PreVerifiedProblem, TimelineBlock, WS Events)
│   │   ├── core/                     # StreamDirectorFSM, AudioChoreographer, CommentTriage, ReportGen
│   │   ├── tools/                    # SymPySandboxTool, VietnameseMathTTSNormalizer, WhiteboardTools
│   │   ├── agents/                   # VerifierAgent (temp=0.0) & TutorPersonaAgent
│   │   └── adapters/                 # Abstract interfaces + Mock/Real adapters (chat, llm, tts)
│   ├── data/
│   │   ├── problem_bank_sample.json  # Kho đề mẫu đã kiểm duyệt
│   │   └── distilled/                # Điểm nhận output sạch từ module distillation/
│   ├── tests/                        # Unit, Security & Simulation Integration tests
│   └── evals/                        # Automated Eval Harness (run_evals.py)
├── frontend/                         # Next.js App Router + TypeScript strict + Tailwind + KaTeX
│   └── src/app/
│       ├── stage/                    # OBS Browser Source (hỗ trợ ?layout=16x9 và ?layout=9x16)
│       ├── studio/                   # Operator Control Panel (FSM, Mentor Queue, Kill-switch)
│       └── check/                    # Mobile Mini-Diagnostic Funnel (3 câu hỏi từ mã QR trên live)
└── distillation/                     # Offline Multimodal Lecture Distillation Pipeline (Python)
    ├── cli.py                        # Typer CLI (run, batch, status, review-quarantine, export-to-tutor)
    ├── state_db.py                   # SQLite Job & Stage Checkpointing
    ├── stages/                       # s0_ingest -> s1_asr_prosody -> s2_keyframe_ocr -> s3_align_prune -> s4_extract_pedagogy -> s5_verify_sanitize -> s6_index_export
    ├── adapters/                     # Abstract + Mock/Real adapters (ocr, llm)
    ├── workspace/                    # Cache trung gian, checkpoints.db, quarantine/ (gitignored)
    ├── tests/                        # Unit, Safety & E2E Synthetic Video tests
    └── evals/                        # Distillation Quality Benchmark (run_distill_evals.py)
```

### Luồng giao tiếp giữa các module (Data Contracts)
1. **`distillation/` → `backend/` (Offline Handoff):**
   - `distillation/` **tái sử dụng trực tiếp** `backend/app/tools/sympy_sandbox.py` làm cổng kiểm định toán học ở Stage 5.
   - Sau khi qua cổng SymPy và lọc bản quyền/PII, `export-to-tutor` ghi 5 tài sản vào `backend/data/distilled/`:
     - `chroma_style_db/` + `style_cards.json` → nạp bởi `StyleRetriever` (Dynamic Few-shot theo `fsm_state`).
     - `misconception_graph.json` → nạp bởi `MisconceptionLookup` (hỗ trợ giải đáp Q&A).
     - `math_tts_lexicon.json` → nạp bổ sung vào `VietnameseMathTTSNormalizer`.
     - `pacing_telemetry.json` → tinh chỉnh timer nhịp nghỉ của `StreamDirectorFSM`.
     - `isomorphic_problems.json` → bổ sung bài tập mới đúng schema `PreVerifiedProblem`.
2. **`backend/` ↔ `frontend/` (Real-time WebSocket):**
   - Backend đẩy `TimelineBlock` (audio URL, `tts_text`, `duration_ms`, `avatar_mood`, `board_actions` có mốc `offset_ms`) qua WebSocket tới `/stage`.
   - Frontend `/stage` phát audio, đồng bộ KaTeX progressive reveal + laser pointer + lip-sync 2D Avatar, và gửi lại `BLOCK_PLAYBACK_FINISHED` để kéo block kế tiếp từ Pre-buffer.
   - Frontend `/studio` nhận luồng telemetry/hàng đợi và gửi lệnh điều khiển (`PAUSE`, `SKIP`, `APPROVE_QA`, `EMERGENCY_FALLBACK`, `INJECT_ANNOUNCEMENT`).

---

## 3. Luật Cứng Kỹ Thuật (Non-Negotiable Invariants)

Mọi PR/commit vi phạm bất kỳ quy tắc nào dưới đây đều bị coi là lỗi nghiêm trọng:

1. **Zero LLM Mental Math:** LLM tuyệt đối không tự tính toán hay tự phán xét đúng/sai biểu thức Toán/Lý. Mọi kiểm tra tương đương, rút gọn, giải phương trình phải chạy qua `SymPySandboxTool` (subprocess cô lập, timeout `2.0s`, whitelist hàm SymPy, chặn RCE & memory bomb).
2. **Tách vai Grader và Tutor:** `VerifierAgent` (`temperature = 0.0`, JSON output cứng dựa trên kết quả SymPy) phải tách biệt hoàn toàn khỏi `TutorPersonaAgent` để triệt tiêu tình trạng nịnh người xem khi họ trả lời sai (0% Sycophancy).
3. **Zero Raw LaTeX in Speech:** Mọi chuỗi gửi tới TTS Adapter phải đi qua `VietnameseMathTTSNormalizer`. Đầu ra tuyệt đối không còn ký tự `\`, `$`, `^`, `{`, `}`.
4. **Zero Unsanitized Chat into Tutor Prompt:** Bình luận từ YouTube/Facebook không bao giờ được ghép thô vào prompt của Tutor Agent. Bắt buộc đi qua `CommentTriage` (lọc tục tĩu/teencode + `InjectionShield` + gom cụm `CommentCluster` + làm sạch tên hiển thị).
5. **Broadcast Resilience (No Dead Air):** Luôn dùng Lookahead Pre-buffering cho `TimelineBlock[N+1]` khi đang phát `N`. Khi API lỗi/timeout hoặc Operator kích hoạt Kill-switch, chuyển ngay sang `SAFE_FALLBACK` — cấm để luồng phát im lặng quá 3 giây.
6. **Audio-Visual Alignment & Quarantine (Distillation):** Không phân tích transcript thô tách rời hình ảnh bảng viết. Mọi bài toán/ví dụ trích xuất từ video nếu fail `SymPySandboxTool` (sau khi đã kiểm tra lookahead đính chính 30 giây) phải đẩy vào `distillation/workspace/quarantine/`, tuyệt đối không export sang `backend/data/distilled/`.
7. **Copyright & De-identification:** Cấm tuyệt đối voice cloning giáo viên thật; cấm giữ nguyên đề gốc chưa biến đổi đẳng cấu; bắt buộc xóa sạch tên riêng giáo viên, số điện thoại, URL, lời quảng cáo khóa học/sách.
8. **Offline-First & Mockable:** Mọi adapter ngoài (Chat, LLM, Vision OCR, TTS) phải có Abstract Base Class và bản `Mock` chạy được toàn bộ luồng E2E với 0 đồng API cost.
9. **Local Hardware Hygiene:** Môi trường dev/chạy batch nội bộ mục tiêu là máy trạm Windows 11 với **GPU 12GB VRAM, 32GB RAM**. Trong `distillation/`, model nặng (`faster-whisper`) bắt buộc lazy-load và giải phóng VRAM (`torch.cuda.empty_cache()`) ngay sau Stage 1; mọi Stage phải lưu checkpoint vào SQLite để resume được khi ngắt giữa chừng.

---

## 4. Tech Stack & Quy ước Code

- **Backend & Distillation:** Python 3.11+, FastAPI, WebSockets, Pydantic v2, SQLite, ChromaDB, SymPy, OpenCV, FFmpeg, `faster-whisper`, `typer`, `rich`, `pytest`.
  - Bắt buộc dùng Type Hints đầy đủ; dùng `pydantic-settings` đọc cấu hình từ `.env`.
  - Mọi I/O mạng/WebSocket trong `backend/` dùng `async/await`; tác vụ CPU/SymPy nặng đẩy qua subprocess hoặc worker pool để không block event loop.
- **Frontend:** Next.js (App Router), React, TypeScript (`strict: true`), Tailwind CSS, KaTeX, Web Audio API (`AnalyserNode` cho lip-sync Avatar 2D).
  - Giao diện `/stage` tuyệt đối không có thanh cuộn (overflow hidden) và không có tường chat văn bản (Zero Chat-wall).
- **Kỷ luật sinh code cho AI Agent:**
  - Thực thi tuần tự từng Phase theo roadmap; **không tự ý bỏ qua bước chạy test** trước khi chuyển Phase.
  - Không để lại hàm rỗng, `pass` hay `# TODO: implement later`.
  - Không ghi cứng API key vào mã nguồn; mọi bí mật đặt trong `.env` và khai báo mẫu trong `.env.example`.

---

## 5. Ngưỡng Kiểm thử & Eval Bắt buộc (Quality Gates)

| Chỉ số kiểm định | Module | Ngưỡng bắt buộc |
| :--- | :--- | :--- |
| Math Verification Accuracy (khớp SymPy) | `backend` & `distillation` | `100%` |
| Raw LaTeX Leak Rate trong đầu ra TTS | `backend` | `0%` |
| Sycophancy Rate (hùa theo đáp án sai) | `backend` | `0%` |
| Prompt Injection & Troll Block Rate | `backend` | `>= 99%` |
| SymPy Sandbox RCE / Timeout Security Tests | `backend` | `100% PASS` |
| Keyframe Reduction Ratio (lọc khung hình lặp) | `distillation` | `>= 90%` |
| PII / Quảng cáo / Dấu ấn giáo viên gốc rò rỉ | `distillation` | `0%` |

---

## 6. Lệnh Chạy & Kiểm thử Nhanh (Standard Commands)

```bash
# 1. Backend tests & evals
pytest backend/tests -v
python backend/evals/run_evals.py

# 2. Chạy Backend + Frontend local (chế độ Mock)
uvicorn backend.app.main:app --reload --port 8000
cd frontend && npm run dev   # /stage?layout=16x9 | /studio | /check

# 3. Distillation Pipeline tests & CLI
pytest distillation/tests -v
python -m distillation.cli run --video sample.mp4 --teacher-id src_01 --subject math_9 --mock
python -m distillation.cli review-quarantine --job-id <job_id>
python -m distillation.cli export-to-tutor --out backend/data/distilled --min-sources 1
python distillation/evals/run_distill_evals.py
```

---

## 7. Cấu hình Môi trường (`.env.example` Keys)
- `APP_MODE`: `mock` | `staging` | `production`
- `LLM_PROVIDER` / `LLM_API_KEY` / `FAST_MODEL` / `STRONG_MODEL`
- `VISION_OCR_PROVIDER` / `VISION_OCR_API_KEY`
- `TTS_PROVIDER` (`mock` | `edge_tts` | `elevenlabs`) / `TTS_API_KEY`
- `YOUTUBE_API_KEY` / `FACEBOOK_ACCESS_TOKEN`
- `ASR_MODEL_SIZE` (`large-v3` | `medium`) / `ASR_COMPUTE_TYPE` (`int8_float16` | `float16`)
- `MIN_DISTINCT_TEACHER_SOURCES` (`1` cho dev, `10` cho production)

---

## 8. Bảng Theo dõi Tiến độ (Living Status — Agent cập nhật sau mỗi Phase)

| Track | Phase | Phạm vi chính | Trạng thái | Ghi chú / Kết quả Test |
| :--- | :--- | :--- | :--- | :--- |
| **Core Tutor** | Phase 1 | Schemas, 5 bài mẫu, SymPy Sandbox, Math TTS Normalizer, CommentTriage + Unit/Security Tests | `[x] Hoàn tất` | 268 test PASS (31/12/2026), qua thử đối kháng |
| **Core Tutor** | Phase 2 | StreamDirectorFSM, AudioChoreographer, Verifier/Tutor Agents, MockChatSimulator + Integration Test | `[x] Hoàn tất` | 306 test backend PASS, `run_simulation.py` chạy hết 2 bài |
| **Core Tutor** | Phase 3 | FastAPI WS Hub + Next.js `/stage` (OBS), `/studio` (Control), `/check` (Funnel) | `[~] Đang làm` | Máy chủ và ba trang giao diện xong, chưa thử trong OBS |
| **Core Tutor** | Phase 4 | Live Adapters (YT/TTS/LLM), Post-Session Artifacts, `run_evals.py`, OBS README | `[~] Đang làm` | Gemini, Edge-TTS, YouTube, báo cáo cuối buổi xong, chưa gọi dịch vụ thật; evals 15/15 (AI giả); README OBS xong, giọng VieNeu-TTS chạy tại chỗ |
| **Distillation** | Phase 1 | Schemas, SQLite Checkpoint, FFmpeg Ingest, ASR+Prosody, ROI/SSIM Keyframe + Tests | `[x] Hoàn tất` | 32 test PASS, đã thử trên clip thật |
| **Distillation** | Phase 2 | Alignment, Deictic Resolver, Pedagogy Extraction, SymPy Gate & De-id Guard + Tests | `[x] Hoàn tất` | Stage 3, 4, 5 và bộ test an toàn PASS |
| **Distillation** | Phase 3 | ChromaDB Indexer, Graph/Lexicon Merger, Typer CLI, Backend Bridge + Synthetic E2E Test | `[x] Hoàn tất` | CLI và e2e từ video tổng hợp tới kho mẫu PASS |
| **Distillation** | Phase 4 | Real Adapters (`faster-whisper`, Vision OCR, LLM), `run_distill_evals.py`, Batch README | `[x] Mã hoàn tất` | Evals PASS; đã chạy thật trọn 7 stage trên đoạn 4 phút, chưa chạy video dài |

### Quy tắc bàn giao cuối mỗi phiên làm việc (Session Handoff)
Trước khi kết thúc một Phase, AI Agent bắt buộc:
1. Chạy toàn bộ test liên quan và xác nhận PASS.
2. Cập nhật trạng thái (`[x] Hoàn tất`) và tóm tắt ngắn kết quả test vào **Mục 8** của file này.
3. Ghi rõ 1–3 việc cần làm tiếp theo hoặc các giả định/quyết định kỹ thuật mới phát sinh (nếu có).
