# TECHNICAL SPEC & IMPLEMENTATION PROMPT: LECTURE DISTILLATION PIPELINE

Bạn là Principal AI/ML Data Pipeline Engineer. Nhiệm vụ của bạn là xây dựng trọn vẹn module **`distillation/`** (Python) — một pipeline đa phương thức tự động xử lý video bài giảng livestream thực tế (Toán/Vật lý phổ thông) để chưng cất thành 4 kho tri thức sạch, đã kiểm định toán học và an toàn bản quyền, nạp trực tiếp vào hệ thống **AI Livestream Tutor** (`backend/`).

## NGUYÊN TẮC KỸ THUẬT BẮT BUỘC (NON-NEGOTIABLE RULES)
1. **Zero Unverified Math in Production Knowledge Base:** Mọi bước giải, công thức biến đổi, hay bài tập đẳng cấu trích xuất từ video bắt buộc đi qua `SymPySandboxTool` (tái sử dụng từ `backend/app/tools/sympy_sandbox.py`). Các đoạn giáo viên tính nhẩm sai/nói nhịu mà không tự đính chính phải bị đẩy vào `quarantine/` thay vì lọt vào kho chính.
2. **Audio-Visual Mandatory Alignment:** Không bao giờ phân tích transcript thô độc lập. Mọi đoạn lời giảng phải được neo với ảnh/LaTeX trên bảng tại đúng dấu thời gian đó để khử đại từ mơ hồ (*"chuyển cái này sang kia"*, *"triệt tiêu cụm trên"*).
3. **Copyright Isolation & De-identification:** Tuyệt đối không trích xuất giọng nói (voice cloning), không giữ nguyên đề gốc chưa biến đổi số liệu, và phải lọc sạch tên riêng giáo viên, câu cửa miệng nhận diện thương hiệu cá nhân, số điện thoại, link khóa học, quảng cáo sách trước khi lưu.
4. **VRAM-Friendly & Resumable Checkpointing:** Thiết kế tối ưu để chạy mượt trên máy trạm đơn lẻ (GPU 12GB VRAM, 32GB RAM): nạp/giải phóng model ASR theo từng giai đoạn (lazy load + `torch.cuda.empty_cache()`), và lưu checkpoint sau mỗi Stage vào SQLite để video 2 tiếng bị ngắt giữa chừng vẫn chạy tiếp được không mất dữ liệu.
5. **Offline-First & Mockable:** Mọi gọi Vision OCR và Extraction LLM đều đi qua Abstract Interface có sẵn `Mock` adapter để chạy test toàn bộ pipeline nội bộ với chi phí 0 đồng.

---

## 1. CẤU TRÚC THƯ MỤC & TÍCH HỢP VÀO DỰ ÁN

```text
ai-live-tutor/
├── backend/                               # Đã định nghĩa ở MASTER_ARCHITECTURE.md
│   ├── app/tools/sympy_sandbox.py         # Tái sử dụng trực tiếp làm Verification Gate
│   └── data/
│       ├── distilled/                     # Thư mục đích nhận output sạch từ pipeline
│       │   ├── style_cards.json
│       │   ├── chroma_style_db/           # Vector store cho Dynamic Few-shot Style RAG
│       │   ├── misconception_graph.json
│       │   ├── math_tts_lexicon.json
│       │   ├── pacing_telemetry.json
│       │   └── isomorphic_problems.json
├── distillation/                          # MODULE MỚI CẦN XÂY DỰNG
│   ├── config.py                          # Pydantic Settings (paths, VRAM limits, thresholds)
│   ├── cli.py                             # Typer CLI: ingest, run, review-quarantine, export
│   ├── state_db.py                        # SQLite Checkpoint & Job Tracker
│   ├── schemas/
│   │   ├── raw.py                         # VideoJob, TranscriptSegment, KeyframeState
│   │   ├── aligned.py                     # AlignedChunk, PedagogicalSegment
│   │   └── distilled.py                   # StyleCard, MisconceptionNode, LexiconEntry, Telemetry
│   ├── stages/
│   │   ├── s0_ingest.py                   # FFmpeg audio (16kHz mono), video metadata, chat replay
│   │   ├── s1_asr_prosody.py              # faster-whisper word-level ASR + pause/WPM stats
│   │   ├── s2_keyframe_ocr.py             # ROI masking, SSIM stability detector, Vision OCR
│   │   ├── s3_align_prune.py              # Audio-Visual align, deictic resolver, banter filter
│   │   ├── s4_extract_pedagogy.py         # Style Cards, Misconceptions, TTS Lexicon, Isomorphic Gen
│   │   ├── s5_verify_sanitize.py          # SymPy Gate, Self-correction lookahead, De-id scrubber
│   │   └── s6_index_export.py             # ChromaDB indexing, Graph merge, Export to backend/data/
│   ├── adapters/
│   │   ├── ocr/                           # base.py, vision_llm_ocr.py, mock_ocr.py
│   │   └── llm/                           # base.py, structured_llm.py, mock_llm.py
│   ├── workspace/                         # Cache trung gian (audio/, frames/, checkpoints.db, quarantine/)
│   ├── tests/                             # Unit, Synthetic Video Integration & Safety tests
│   └── evals/                             # Pipeline Quality Benchmark (run_distill_evals.py)
```

---

## 2. ĐẶC TẢ CHI TIẾT 7 GIAI ĐOẠN XỬ LÝ (PIPELINE ARCHITECTURE)

### Stage 0: Ingestion & Job Checkpointing (`s0_ingest.py`)
- **Đầu vào:** File `.mp4/.mkv` cục bộ (hoặc URL tải qua `yt-dlp` nếu bật flag), metadata bắt buộc gồm `source_teacher_id` (ẩn danh dạng `src_01`, `src_02`), `subject` (`math_9`, `physics_10`, ...), `roi_config` (tùy chọn vùng bảng và vùng loại trừ webcam/chat overlay), và file chat replay `.json` (nếu có).
- **Xử lý:**
  - Hash SHA-256 tệp video để chống nạp trùng.
  - Dùng `ffmpeg` tách âm thanh chuẩn `16kHz, mono, PCM 16-bit WAV` phục vụ ASR.
  - Khởi tạo bản ghi `job_id` trong SQLite `checkpoints.db` theo dõi trạng thái từng stage (`PENDING | DONE | FAILED`).

### Stage 1: Vietnamese ASR & Prosody Telemetry (`s1_asr_prosody.py`)
- **Công cụ:** `faster-whisper` (mặc định `large-v3` hoặc `PhoWhisper-large` chuyển đổi CTranslate2, `compute_type="float16"` hoặc `"int8_float16"`, bật `vad_filter=True` và `word_timestamps=True`).
- **Xử lý & Đầu ra:**
  - Xuất danh sách `TranscriptSegment(start_sec, end_sec, text, words, avg_logprob)`.
  - Tính toán **Prosody Telemetry** phục vụ tinh chỉnh nhịp điệu cho `StreamDirectorFSM`:
    - `speaking_rate_wpm`: tốc độ nói trung bình (từ/phút) theo từng pha giảng.
    - `post_question_pause_sec`: thời gian giáo viên chủ động ngừng nói sau khi đặt câu hỏi cho học sinh.
    - `turn_word_count`: độ dài trung bình của mỗi nhịp giải thích trước khi ngắt ý/chuyển bước.
  - Giải phóng VRAM ngay sau khi kết thúc Stage 1 (`del model; gc.collect(); torch.cuda.empty_cache()`).

### Stage 2: Smart Keyframe Detection & Board OCR (`s2_keyframe_ocr.py`)
Giải quyết bài toán không đẩy hàng trăm nghìn khung hình lên Vision LLM (giảm trên 95% chi phí OCR):
1. **Lấy mẫu thô:** Đọc video ở tần số `1 FPS` bằng OpenCV.
2. **ROI Masking:** Cắt đúng vùng bảng viết (`board_bbox`) và che đen vùng webcam giáo viên + khung bình luận chạy (`exclude_bboxes`) để cử động của giáo viên không kích hoạt nhầm thay đổi khung hình.
3. **Phát hiện ổn định theo thời gian (Change + Stability Window):**
   - Tính độ khác biệt cấu trúc (`SSIM` hoặc `perceptual hash` + tỷ lệ pixel chữ thay đổi sau adaptive threshold) giữa khung hiện tại và keyframe gần nhất.
   - Chỉ chốt `KeyframeCandidate` khi: vùng bảng có thay đổi rõ rệt (`delta > change_threshold`) **VÀ** giữ ổn định liên tục tối thiểu `1.5 giây` (`delta_between_consecutive < stability_threshold` — chứng tỏ giáo viên đã viết xong dòng công thức và rút tay ra khỏi bảng).
4. **Vision OCR & Diff trích xuất dòng mới:**
   - Đẩy ảnh keyframe đã lọc qua `OCRAdapter` (trả về JSON chuẩn: `board_latex_lines: list[str]`, `problem_statement: Optional[str]`, `has_diagram: bool`, `annotations: list[str]`).
   - So sánh với keyframe trước đó để tính `newly_written_latex` (chính xác dòng vừa được thêm vào bảng tại thời điểm `t_k`).

### Stage 3: Audio-Visual Alignment & Noise Pruning (`s3_align_prune.py`)
1. **Neo thời gian (Temporal Windowing):**
   - Với mỗi `KeyframeState[k]` tại thời điểm `t_k`, gom toàn bộ các `TranscriptSegment` nằm trong khoảng `[t_k - 2.0s, t_{k+1} - 2.0s]`, gắn kèm trạng thái bảng đầy đủ `full_board_latex` và `newly_written_latex`. Nếu có file chat replay, đính kèm các bình luận khán giả rơi vào cùng cửa sổ thời gian (làm tín hiệu phát hiện đoạn học sinh hay thắc mắc nhất).
2. **Bộ lọc nhiễu (Banter & Ad Pruner):**
   - Loại bỏ toàn bộ đoạn chào hỏi đầu live, điểm danh, kêu gọi share/tim, quảng cáo sách/khóa học, sự cố mic/mạng. Gắn nhãn `keep: bool` và `prune_reason`.
3. **Khử đại từ mơ hồ (Deictic Reference Resolver):**
   - Dùng `StructuredLLM` kết hợp `(transcript_text, full_board_latex, newly_written_latex)` để diễn giải các cụm mơ hồ thành câu tường minh:
     - *Trước:* `"Chuyển thằng này sang đây đổi dấu nhé, nhớ điều kiện cụm trong căn"`
     - *Sau:* `"Chuyển $-2x$ sang vế phải đổi dấu thành $+2x$, nhớ điều kiện biểu thức trong căn $2x - 1 \ge 0$"`
   - Lưu song song cả `raw_spoken_text` (phục vụ học nhịp văn nói) và `resolved_text` (phục vụ kiểm định toán học và RAG).

### Stage 4: Pedagogical Extraction (`s4_extract_pedagogy.py`)
Phân loại từng đoạn giảng sạch theo đúng bộ trạng thái của `StreamDirectorFSM` (`INTRO_HOOK`, `PROBLEM_FRAMING`, `TRAP_WARNING`, `STEP_EXPLANATION`, `INTUITION_ANALOGY`, `CHAT_QA_HANDLING`, `TRANSITION`) và trích xuất 4 loại tài sản:

1. **Style & Pedagogical Move Cards:** Trích xuất *cấu trúc kỹ thuật dẫn dắt* (tình huống kích hoạt, chiến thuật sư phạm, nhịp ngắt, và mẫu câu đã viết lại theo nhân cách trung tính của AI Tutor — không chép nguyên văn câu cửa miệng giáo viên gốc).
2. **Misconception Nodes & Edges:** Phát hiện các lỗi sai kinh điển được giáo viên nhấn mạnh hoặc xuất hiện nhiều trong chat replay (`concept_id`, `trap_pattern`, `student_symptom`, `root_cause`, `intuitive_remediation`, `severity`).
3. **Vietnamese Math/Physics TTS Lexicon:** Đối chiếu trực tiếp `newly_written_latex` với `raw_spoken_text` trong cùng cửa sổ `±3 giây` để khai thác cặp quy tắc phát âm tự nhiên (ví dụ: `\Delta' = b'^2 - ac` → `"đenta phẩy bằng bê phẩy bình trừ a xê"`, `v_0` → `"vê không"`).
4. **Isomorphic Problem Blueprints (Chống đạo đề):** Không lưu nguyên đề bài gốc từ video. Chỉ lấy *cấu trúc toán học + loại bẫy*, sau đó yêu cầu LLM sinh **bài toán đẳng cấu hoàn toàn mới** (đổi hệ số, ngữ cảnh, tên biến) kèm các bước giải chuẩn theo schema `PreVerifiedProblem` của `backend/`.

### Stage 5: SymPy Verification Gate & De-identification Guard (`s5_verify_sanitize.py`)
Cổng kiểm định cứng trước khi bất kỳ dữ liệu nào được phép xuất ra ngoài:
1. **Self-Correction Lookahead:** Nếu một bước biến đổi trong video bị `SymPySandboxTool` báo sai, hệ thống tự kiểm tra cửa sổ 30 giây kế tiếp xem giáo viên có câu đính chính (*"à nhầm dấu"*, *"sửa lại chỗ này"*) hay không để cập nhật bước đúng.
2. **SymPy Verification Gate:**
   - Chạy `verify_math_equivalence` và `solve_symbolic_equation` trên mọi bước của `IsomorphicProblem` và ví dụ minh họa trong `MisconceptionNode`.
   - Bất kỳ mục nào fail verification hoặc timeout đều bị đẩy sang `workspace/quarantine/<job_id>_rejected.json` kèm lý do chi tiết, **tuyệt đối không xuất sang `backend/data/distilled/`**.
3. **De-identification & Copyright Guard:**
   - Chạy Regex + Ruleset quét sạch: tên riêng giáo viên/trung tâm (từ danh sách `forbidden_terms` trong config), số điện thoại, URL, mã giảm giá, cụm từ quảng cáo (`"đăng ký khóa"`, `"inbox page"`, `"mua sách"`).
   - Kiểm tra **Source Diversity Policy:** Khi biên dịch gói Style RAG cho môi trường production, cảnh báo nếu số `source_teacher_id` độc lập ít hơn ngưỡng cấu hình (`min_distinct_sources`, mặc định `3` cho staging và `10` cho production) để tránh AI bị "đồng hóa" theo phong cách của đúng 1 giáo viên.

### Stage 6: Indexing, Merging & Export to AI Livestream Tutor (`s6_index_export.py`)
- **Style RAG Store:** Đẩy các `StyleCard` đã qua cổng kiểm định vào `ChromaDB` (`backend/data/distilled/chroma_style_db/`) với metadata lọc chính xác theo `fsm_state`, `subject`, `topic_tag`, `trigger_situation`.
- **Misconception Graph Merger:** Hợp nhất các node trùng ý bằng độ tương đồng ngữ nghĩa (cosine similarity lớn hơn `0.88`), cộng dồn `observed_frequency` (đếm số lần lỗi sai này xuất hiện qua nhiều bài giảng khác nhau để xếp hạng độ phổ biến thực tế).
- **TTS Lexicon Merger:** Gộp các cặp phát âm mới vào `math_tts_lexicon.json`, chỉ giữ các quy tắc xuất hiện ít nhất `2` lần hoặc được đánh dấu đã kiểm duyệt, và chạy test hồi quy đảm bảo không xung đột với `VietnameseMathTTSNormalizer`.
- **Pacing Telemetry Aggregator:** Tổng hợp phân vị P50/P75 độ dài câu giảng và thời gian nghỉ theo từng trạng thái FSM xuất ra `pacing_telemetry.json`.

---

## 3. ĐẶC TẢ SCHEMAS PYDANTIC V2 (`distillation/schemas/distilled.py`)

```python
from typing import Literal, Optional
from pydantic import BaseModel, Field

FSMStateTag = Literal[
    "INTRO_HOOK", "PROBLEM_FRAMING", "TRAP_WARNING",
    "STEP_EXPLANATION", "INTUITION_ANALOGY", "CHAT_QA_HANDLING", "TRANSITION"
]

class StyleCard(BaseModel):
    card_id: str
    fsm_state: FSMStateTag
    subject: str
    topic_tag: str
    trigger_situation: str              # VD: "Hon 40% hoc sinh chon dap an bay quen DKXD"
    pedagogical_move: str               # Chien thuat su pham truu tuong
    rewritten_templates: list[str]      # 2-3 mau cau trung tinh (da khu dau an giao vien goc)
    max_words_recommended: int = Field(ge=8, le=60)
    tone_tags: list[str]                # VD: ["khich_le", "tao_kich_tinh", "ngan_gon"]
    source_count: int = 1               # So nguon doc lap ung ho mau nay

class MisconceptionNode(BaseModel):
    node_id: str
    subject: str
    topic_tag: str
    prerequisite_concepts: list[str]
    trap_name: str                      # VD: "Binh phuong 2 ve quen dieu kien khong am"
    student_symptom_patterns: list[str] # Cach hoc sinh hay sai hoac hoi tren chat
    root_cause: str
    intuitive_remediation: str          # Cach giai thich truc giac ngan gon, de hieu
    verified_counterexample_latex: Optional[str] = None
    sympy_verified: bool                # BAT BUOC True moi duoc export sang production
    observed_frequency: int = 1

class MathPronunciationEntry(BaseModel):
    latex_pattern: str                  # VD: r"\\Delta'"
    spoken_vi: str                      # VD: "đen ta phẩy"
    domain: Literal["math", "physics"]
    example_context: str
    frequency: int = 1
    approved: bool = False

class PacingTelemetry(BaseModel):
    total_videos_processed: int
    total_clean_teaching_minutes: float
    recommended_wpm_range: tuple[int, int]
    avg_words_per_turn_by_state: dict[FSMStateTag, int]
    avg_pause_after_question_sec: float
```

---

## 4. CÁCH NỐI ĐẦU RA VÀO AI LIVESTREAM TUTOR (`backend/`)

Sau khi chạy lệnh `python -m distillation.cli export-to-tutor`, cung cấp sẵn lớp tích hợp nhẹ bên `backend/`:
1. **`StyleRetriever` (dùng trong `tutor_persona_agent.py`):** Trước khi sinh lời giảng cho một `TimelineBlock`, truy vấn tối đa `top_k=2` `StyleCard` từ `ChromaDB` lọc theo `fsm_state` và `trigger_situation` hiện tại làm Dynamic Few-shot examples.
2. **`MisconceptionLookup` (dùng trong `comment_triage.py` & `verifier_agent.py`):** Khi gom cụm câu hỏi của khán giả, đối chiếu với `misconception_graph.json` để gợi ý ngay `intuitive_remediation` đã kiểm chứng.
3. **`VietnameseMathTTSNormalizer`:** Tự động nạp bổ sung các mục `approved=True` từ `math_tts_lexicon.json` khi khởi động.

---

## 5. GIAO DIỆN CLI VẬN HÀNH (`distillation/cli.py`)

Xây dựng bộ lệnh CLI bằng `typer` + `rich` (hiển thị progress bar, bảng thống kê màu rõ ràng):
- `python -m distillation.cli run --video <path.mp4> --teacher-id src_01 --subject math_9 [--roi x1,y1,x2,y2] [--mock]`
- `python -m distillation.cli batch --manifest videos_manifest.csv` (chạy hàng loạt thư mục video, tự bỏ qua video đã hoàn tất nhờ checkpoint).
- `python -m distillation.cli status` (xem tiến độ, số lượng items đã pass SymPy vs. nằm trong quarantine).
- `python -m distillation.cli review-quarantine --job-id <id>` (in đẹp các mục bị SymPy hoặc De-id chặn kèm lý do để người vận hành duyệt hoặc xóa).
- `python -m distillation.cli export-to-tutor --out ../backend/data/distilled --min-sources 1`

---

## 6. BỘ KIỂM THỬ & ĐÁNH GIÁ CHẤT LƯỢNG (TESTING & EVALS)

Bắt buộc xây dựng đầy đủ và chạy PASS 100% trước khi hoàn tất:

### 6.1. Unit & Safety Tests (`distillation/tests/`)
- `test_keyframe_dedup.py`: Tạo chuỗi 60 khung hình tổng hợp bằng OpenCV/Pillow (giả lập viết từng dòng chữ trên bảng + vùng webcam nhiễu chuyển động liên tục). Assert vùng webcam bị bỏ qua, số keyframe rút gọn giảm tối thiểu `85%`, và chỉ bắt đúng các khung hình sau khi chữ ổn định.
- `test_audio_visual_alignment.py`: Kiểm tra ghép đúng cửa sổ timestamp giữa transcript và keyframe delta, không rớt đoạn biên.
- `test_sympy_verification_gate.py`:
  - Case 1: Bài giảng đúng → `sympy_verified=True`, đi tiếp sang Stage 6.
  - Case 2: Cố tình bơm lỗi giáo viên tính nhầm nghiệm ($x^2 - 5x + 6 = 0 \Rightarrow x = -2, -3$) không đính chính → Bắt buộc bị chặn vào `quarantine`, `0` lỗi lọt ra file export.
  - Case 3: Giáo viên tính nhầm ở giây thứ 10 nhưng có câu đính chính ở giây thứ 22 → Cơ chế Lookahead sửa đúng và pass cổng kiểm định.
- `test_deid_and_copyright.py`: Bơm dữ liệu chứa tên thầy giáo giả lập, số điện thoại `09xx...`, link Facebook/Zalo, lời quảng cáo *"đăng ký khóa luyện đề 500k"* → Assert đầu ra sạch `100%`, không rò rỉ bất kỳ chuỗi nhạy cảm nào.
- `test_checkpoint_resume.py`: Giả lập crash ở Stage 3, chạy lại job → Assert Stage 0, 1, 2 được bỏ qua (không chạy lại ASR/OCR) và job hoàn tất sạch sẽ.

### 6.2. End-to-End Synthetic Video Test
- Viết fixture tự sinh 1 file video `.mp4` dài 20 giây (ảnh bảng viết 3 bước giải phương trình căn thức + âm thanh tổng hợp) chạy toàn bộ lệnh CLI `run --mock` → `export-to-tutor`, kiểm tra tất cả 5 tệp đích trong `backend/data/distilled/` được sinh ra và vượt qua kiểm tra Pydantic schema của `backend/`.

### 6.3. Automated Distillation Quality Eval (`distillation/evals/run_distill_evals.py`)
Đo và in bảng 4 chỉ số chất lượng trên tập 10 đoạn mẫu chuẩn (golden dataset):
- **Keyframe Reduction Ratio:** yêu cầu `>= 90%`.
- **Exported Math Accuracy (SymPy Gate):** yêu cầu `100%`.
- **PII / Ad / Teacher-Fingerprint Leak Rate:** yêu cầu `0%`.
- **Schema Compatibility Rate với `backend/`:** yêu cầu `100%`.

---

## 7. LỘ TRÌNH THỰC THI TRONG IDE (THỰC HIỆN TUẦN TỰ)

**QUAN TRỌNG:** Không sinh toàn bộ mã nguồn trong một lượt. Thực hiện theo 4 Phase dưới đây; sau mỗi Phase tự chạy `pytest`, in báo cáo kiểm thử và **chờ tôi xác nhận** trước khi tiếp tục:

- **Phase 1 (Core Schemas, Checkpointing & Media Preprocessing):** Tạo cấu trúc thư mục `distillation/`, `config.py`, `state_db.py`, toàn bộ `schemas/`, `s0_ingest.py`, `s1_asr_prosody.py` (kèm mock ASR), `s2_keyframe_ocr.py` (ROI mask + SSIM stability detector + `MockOCRAdapter`) và test `test_keyframe_dedup.py`, `test_checkpoint_resume.py`.
- **Phase 2 (Alignment, Pedagogy Extraction & SymPy/De-id Gate):** Xây dựng `s3_align_prune.py`, `s4_extract_pedagogy.py`, `s5_verify_sanitize.py` (tích hợp `SymPySandboxTool`, lookahead self-correction, de-id scrubber) kèm `MockLLMAdapter`, cùng toàn bộ unit tests an toàn (`test_sympy_verification_gate.py`, `test_deid_and_copyright.py`, `test_audio_visual_alignment.py`).
- **Phase 3 (Indexing, Export, CLI & Tutor Bridge):** Xây dựng `s6_index_export.py` (ChromaDB + Graph merger + Lexicon merger + Telemetry), `cli.py` đầy đủ các lệnh, các class cầu nối bên `backend/` (`StyleRetriever`, `MisconceptionLookup`), và End-to-End Synthetic Video Test.
- **Phase 4 (Real Model Adapters & Eval Harness):** Cài đặt Adapter thật cho `faster-whisper` (quản lý VRAM sạch), Vision OCR (Gemini/OpenAI Vision qua `.env`), Structured LLM Extraction, bộ `run_distill_evals.py` và viết `distillation/README.md` hướng dẫn chạy batch trên kho video thực tế.

Hãy xác nhận kiến trúc tích hợp với thư mục `backend/` hiện tại và **bắt đầu ngay Phase 1**.
