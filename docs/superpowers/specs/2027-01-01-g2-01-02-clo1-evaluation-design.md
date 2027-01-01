# Spec triển khai G2-01 & G2-02: Thực nghiệm Retrieval & Đánh giá Ragas (CLO1)

**Ngày:** 2027-01-01  
**Phạm vi:** `G2-01` (Bước 1: So sánh 4 phương pháp tìm kiếm) & `G2-02` (Bước 2: Đánh giá 3 mô hình trả lời với Ragas)  
**Phụ trách theo kế hoạch:** Lê Phương Linh (TV2) — Phối hợp: Phạm Phương Anh (TV1) & Cả nhóm  
**Phụ thuộc:** `G1-06` (ChromaDB đã nạp dữ liệu), `G1-07` (API keys & MLflow), `G1-08` (`data/golden_dataset.csv`)

---

## 1. Mục tiêu & Lý do (Intent & Why)
Đáp ứng chuẩn đầu ra **CLO1**: có thực nghiệm định lượng và so sánh khoa học trên tập kiểm thử chuẩn (`data/golden_dataset.csv`, 30+ câu hỏi thuộc 6 nhóm tài liệu PTIT) nhằm:
1. **Bước 1 (`G2-01`):** Đánh giá 4 phương pháp tìm kiếm (`BM25`, `Vietnamese-Bi-Encoder`, `BGE-M3`, `Google Embedding`) tại `top_k=3` và `top_k=5`, chọn ra **1–2 bộ tìm kiếm tối ưu nhất** về độ chính xác và độ trễ.
2. **Bước 2 (`G2-02`):** Ghép 1–2 bộ tìm kiếm tốt nhất từ Bước 1 với 3 mô hình ngôn ngữ miễn phí (`Gemini`, `Llama 3`, `Mistral`), chấm điểm bằng **Ragas** (4 chỉ số) + **Latency**, log toàn bộ lên **MLflow** (`PTIT-RAG-Evaluation`) để chốt cấu hình sản phẩm đưa vào FastAPI (`G2-04`).

---

## 2. Phạm vi (Goals, Non-goals, Anti-goals)
- **Goals:**
  - Cài đặt giao diện truy vấn thống nhất cho 4 retriever trong `app/src/retrieval/retrievers.py`.
  - Cài đặt pipeline đánh giá Bước 1 trong `app/src/evaluation/eval_retrieval.py` (đo `Hit Rate@k`, `MRR@k` / `Precision@k`, `Recall@k`, `Latency_ms`, log lên MLflow, xuất bảng tổng hợp CSV/JSON).
  - Cài đặt pipeline đánh giá Bước 2 trong `app/src/evaluation/eval_ragas.py` (sinh câu trả lời từ 3 LLM trên tập `golden_dataset.csv`, chấm 4 metric Ragas: `faithfulness`, `answer_relevancy`, `context_precision`, `context_recall`, đo `llm_latency_ms` & `total_latency_ms`, log lên MLflow, xuất bảng so sánh chốt cấu hình tối ưu).
  - Có unit test (mock model/API/MLflow) cho cả `retrievers.py`, `eval_retrieval.py` và `eval_ragas.py`.
- **Non-goals:**
  - Không fine-tune model gốc (theo phương pháp đã chốt trong `Ke_hoach_du_an_PTHTTM.md`, chạy trên máy không có GPU).
  - Chưa tích hợp FastAPI `/chat` hoặc Prompt Registry (thuộc `G2-03`, `G2-04`, `G2-06`).
- **Anti-goals:**
  - Không gọi API embedding lặp đi lặp lại mỗi lần chạy nếu corpus chưa đổi (dễ hết quota free-tier và chậm) -> cần cache embedding theo corpus/model.
  - Không để Ragas mặc định gọi OpenAI API (vì dự án không dùng OpenAI key).

---

## 3. Hiện trạng & Ràng buộc kỹ thuật (Current State & Constraints)
- **Các file hiện có (đang là stub `NotImplementedError`):**
  - `app/src/retrieval/retrievers.py`: `retrieve_documents(query, method="google_embedding", top_k=5)`
  - `app/src/evaluation/eval_retrieval.py`: `evaluate_retrievers()`
  - `app/src/evaluation/eval_ragas.py`: `evaluate_rag_matrix()`
- **Thư viện đã có trong `app/requirements.txt`:** `rank-bm25`, `sentence-transformers`, `chromadb`, `google-genai`, `groq`, `ragas>=0.2.6`, `datasets`, `mlflow`, `pandas`, `pyyaml`.
- **Tập dữ liệu chuẩn (`app/data/golden_dataset.csv`):** Gồm các cột `id`, `question`, `ground_truth`, `reference_context`, `source_file`, `page_number`, `doc_group`.
- **Model API khả dụng theo `app/scripts/test_llm_connections.py`:**
  - Gemini Chat: fallback `("gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-2.5-flash")`
  - Google Embedding: fallback `("gemini-embedding-001", "text-embedding-004")`
  - Groq Llama 3: `llama-3.1-8b-instant` / `llama-3.3-70b-versatile`
  - Mistral: qua Groq (`mistral-saba-24b` / `mixtral-8x7b-32768`) hoặc HuggingFace Inference API (`HF_TOKEN`).
- **MLflow:** Tracking URI lấy từ `get_settings().mlflow_tracking_uri` (mặc định `http://localhost:5000`), experiment `PTIT-RAG-Evaluation`.

---

## 4. Kiến trúc & Các quyết định thiết kế (Brainstorming & Approaches)

### Quyết định 1: Cách tổ chức 4 bộ tìm kiếm trên cùng tập chunks (`G2-01`)
- **Phương án A (Đề xuất — Đọc chung corpus từ ChromaDB + Index/Cache theo method):**
  - Lấy toàn bộ `(ids, documents, metadatas)` từ `ChromaDB` collection (`ptit_docs`) làm tập chunks chuẩn duy nhất.
  - Mỗi method xây dựng index/vector riêng trên đúng tập chunks này:
    1. `bm25`: tách từ tiếng Việt đơn giản (lowercase + regex/whitespace) dùng `BM25Okapi` (`rank-bm25`).
    2. `vietnamese_bi_encoder`: dùng `SentenceTransformer("bkai-foundation-models/vietnamese-bi-encoder")`, cache vector ra `data/cache/emb_vi_bi_encoder.npz`.
    3. `bge_m3`: dùng `SentenceTransformer("BAAI/bge-m3")`, cache vector ra `data/cache/emb_bge_m3.npz`.
    4. `google_embedding`: gọi `genai.Client.models.embed_content` (batching + sleep nhẹ tránh rate limit), cache vector ra `data/cache/emb_google.npz`.
  - *Lý do chọn:* Đảm bảo 4 phương pháp so sánh công bằng trên **cùng một tập chunks**, không cần tạo 4 ChromaDB collection riêng lẻ, chạy lại cực nhanh nhờ cache.

### Quyết định 2: Định nghĩa Ground-truth Matching & Metrics cho `G2-01`
Vì `golden_dataset.csv` lưu `source_file` và `page_number` cho mỗi câu hỏi:
- Một chunk trả về được coi là **khớp đúng nguồn (hit)** khi `metadata["source"] == row["source_file"]` (so khớp tên file chuẩn hóa) **và** `int(metadata["page"]) == int(row["page_number"])`.
- Các chỉ số đo cho từng `(method, top_k)` với `top_k in (3, 5)`:
  - `hit_rate_at_k`: Tỷ lệ câu hỏi có ít nhất 1 chunk khớp đúng nguồn trong top-k.
  - `mrr_at_k`: Mean Reciprocal Rank (1 / thứ hạng của chunk đúng đầu tiên).
  - `precision_at_k`: Tỷ lệ chunk đúng trong top-k trả về.
  - `avg_latency_ms`: Thời gian truy vấn trung bình (ms/câu).
- Xuất bảng xếp hạng ra `app/data/eval_retrieval_results.csv` và log toàn bộ params/metrics/artifact lên MLflow.

### Quyết định 3: Cấu hình Ragas Evaluator không dùng OpenAI & Chống Rate-Limit (`G2-02`)
- **Vấn đề:** `ragas` mặc định dùng `OpenAI` làm LLM/Embedding giám khảo.
- **Giải pháp đề xuất:**
  - Dùng LLM giám khảo miễn phí qua `Gemini` (hoặc bọc `google-genai` / `ChatGoogleGenerativeAI` tương thích `ragas.llms.BaseRagasLLM`) và Embedding giám khảo dùng `SentenceTransformer` local (ví dụ `vietnamese-bi-encoder` hoặc `Google Embedding`) để **không phụ thuộc OpenAI key**.
  - Khi chạy ma trận `(1-2 top retrievers) x (3 LLMs: Gemini, Llama 3, Mistral)`:
    - Thêm tham số `sleep_seconds` (mặc định `2.0s` giữa các request) và `max_samples` (hỗ trợ chạy thử nhanh `--limit 5` trước khi chạy full 30+ câu).
    - Nếu một LLM gặp rate-limit (429), retry có backoff ngắn hoặc ghi nhận lỗi từng câu thay vì làm hỏng cả run.
  - Log mỗi cấu hình `(retriever, llm)` thành 1 MLflow run với 4 chỉ số Ragas (`faithfulness`, `answer_relevancy`, `context_precision`, `context_recall`) + `avg_retrieval_ms`, `avg_llm_ms`, `avg_total_ms`, kèm bảng tổng hợp `app/data/eval_ragas_summary.csv`.

---

## 5. Thiết kế chi tiết giao diện & Các file triển khai

### Task G2-01A: `app/src/retrieval/retrievers.py`
- `SUPPORTED_METHODS = ("bm25", "vietnamese_bi_encoder", "bge_m3", "google_embedding")`
- `class BaseRetriever` hoặc các hàm/class tách biệt theo method có cơ chế lazy-load model + cache embedding:
  - `retrieve_documents(query: str, method: str = "google_embedding", top_k: int = 5) -> list[dict[str, Any]]`
  - Trả về danh sách chuẩn hóa giống `vector_store.query_collection`: `{"id": str, "text": str, "metadata": dict, "score": float}`.

### Task G2-01B: `app/src/evaluation/eval_retrieval.py`
- `compute_retrieval_metrics(retrieved: list[dict], source_file: str, page_number: int) -> dict[str, float]`
- `evaluate_retrievers(methods=..., top_ks=(3, 5), dataset_path=..., log_mlflow=True, limit=None) -> pd.DataFrame`
- Hỗ trợ chạy CLI: `python -m src.evaluation.eval_retrieval --top-k 3 5 --limit 5`

### Task G2-02: `app/src/evaluation/eval_ragas.py`
- `generate_answer_with_llm(question: str, context: str, llm_name: str) -> tuple[str, float]` (hỗ trợ `gemini`, `llama3`, `mistral`, trả về `(answer, latency_ms)`).
- `run_ragas_scoring(samples: list[dict], judge_llm=..., judge_embeddings=...) -> dict[str, float]`
- `evaluate_rag_matrix(retrievers=..., llms=("gemini", "llama3", "mistral"), top_k=5, sleep_seconds=2.0, limit=None, log_mlflow=True) -> pd.DataFrame`
- Hỗ trợ chạy CLI: `python -m src.evaluation.eval_ragas --retrievers bge_m3 --llms gemini llama3 mistral --limit 5`

### Kiểm thử (Unit Tests)
- `app/tests/test_retrievers.py`: Test BM25 thực tế trên corpus giả, test fallback/validation `method` không hợp lệ, test mock `SentenceTransformer` và `genai.Client` embed_content.
- `app/tests/test_eval_clo1.py`: Test `compute_retrieval_metrics`, test `evaluate_retrievers` và `evaluate_rag_matrix` với mock retriever, mock LLM và mock MLflow.
