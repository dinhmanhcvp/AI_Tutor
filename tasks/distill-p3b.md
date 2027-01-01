# distill-p3b: cầu nối bên backend (StyleRetriever, MisconceptionLookup, từ điển đọc)

Spec: `DISTILLATION_PIPELINE_SPEC.md` mục 4. Đọc thêm `distillation/schemas/distilled.py` (chỉ xem trường, backend KHÔNG được import `distillation`), `backend/app/core/text_embedding.py`, `backend/app/agents/tutor_persona_agent.py`, `backend/app/agents/verifier_agent.py`.
Phạm vi: `backend/app/tools/distilled_knowledge.py` (mới), `backend/app/agents/tutor_persona_agent.py`, `backend/app/agents/verifier_agent.py`, `backend/app/tools/math_tts_normalizer.py` (chỉ thêm phần nạp từ điển), `backend/tests/test_distilled_knowledge.py`, `handoff/distill-p3b.md`. Agent khác đang làm `distillation/`. Không cài gói, không tải model.

Dữ liệu ở `backend/data/distilled/`: `misconception_graph.json`, `math_tts_lexicon.json` dạng `{"version","items":[...]}`; `chroma_style_db/`, collection `style_cards`, metadata `fsm_state, subject, topic_tag, trigger_situation, embedding_name`, document là JSON của StyleCard, embedding từ `embed_text`.

## Cần có
1. `StyleRetriever(data_dir)`: `search(fsm_state, situation, subject=None, top_k=2)` lọc theo metadata, import chromadb lười. Thiếu thư mục, thiếu gói, sai `embedding_name`, file hỏng đều trả `[]` và ghi log một lần; buổi live không bao giờ sập vì kho mẫu.
2. `MisconceptionLookup(data_dir)`: `match(text, subject=None)` trả node khớp tốt nhất trên ngưỡng, hoặc None. Bỏ qua node `sympy_verified != true`. Câu lạc đề phải ra None.
3. `tutor_persona_agent`: nhận `style_retriever` tùy chọn, đưa tối đa 2 mẫu vào prompt như ví dụ văn phong (dữ liệu, không phải chỉ thị). `verifier_agent`: nhận `misconception_lookup` tùy chọn, chỉ dùng để gợi ý khi câu hỏi đã qua kiểm chứng hoặc thay cho mentor bằng lời giải thích đã kiểm chứng; không bao giờ đổi kết quả đúng/sai của SymPy. Không truyền gì thì hành vi cũ giữ nguyên từng chữ.
4. Normalizer: `load_distilled_lexicon(path)` chỉ nhận mục `approved=True`, không đè quy tắc có sẵn, bỏ mục mà lời đọc còn ký tự LaTeX. Khớp theo ranh giới: pattern `v_0` không được ăn vào `v_01`, `a` không được ăn vào `\alpha`. File hỏng hay thiếu thì bỏ qua. Không tự nạp lúc import; test hiện có phải giữ nguyên kết quả.

Test mỗi mục. Nghiệm thu: `python -m pytest backend/tests -q` PASS, `python backend/run_simulation.py` chạy hết.
