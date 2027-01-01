# Kế hoạch triển khai G2-01 & G2-02: Thực nghiệm Retrieval & Đánh giá Ragas (CLO1)

> **Dành cho người/agent thực thi:** Áp dụng quy trình TDD từng bước theo `superpowers:executing-plans` hoặc `superpowers:subagent-driven-development`. Đánh dấu `[x]` khi hoàn thành từng bước. **(Hiện tại chỉ lập plan, chưa triển khai code).**

**Mục tiêu:** Cài đặt hoàn chỉnh 4 bộ tìm kiếm (`BM25`, `Vietnamese-Bi-Encoder`, `BGE-M3`, `Google Embedding`), script thực nghiệm Bước 1 (`G2-01`) so sánh hiệu năng tìm kiếm trên `golden_dataset.csv`, và script thực nghiệm Bước 2 (`G2-02`) đánh giá 3 LLM (`Gemini`, `Llama 3`, `Mistral`) bằng `Ragas` + `Latency` log lên `MLflow`.

**Kiến trúc:** Dùng chung một nguồn chunks lấy từ `ChromaDB` (`ptit_docs`), build index/embedding theo từng phương pháp với cơ chế cache vector ra `data/cache/*.npz` để tránh gọi lại API hoặc tính lại nhiều lần. Ở Bước 2, cấu hình `Ragas` dùng LLM giám khảo miễn phí (`Gemini`) và Embedding không phụ thuộc OpenAI, chạy ma trận có `sleep_seconds` chống rate-limit và log toàn bộ kết quả lên experiment `PTIT-RAG-Evaluation` trên `MLflow`.

**Tech Stack:** Python 3.10+, `rank-bm25`, `sentence-transformers`, `chromadb`, `google-genai`, `groq`, `ragas>=0.2.6`, `datasets`, `mlflow`, `pandas`, `numpy`, `pytest`, `ruff`.

**Spec:** [2027-01-01-g2-01-02-clo1-evaluation-design.md](file:///d:/Giao-trinh-PTIT/PTHTTM/Project_AI-Assistants_Based-Document/docs/superpowers/specs/2027-01-01-g2-01-02-clo1-evaluation-design.md)

## Ràng buộc toàn cục (Global Constraints)
- Làm việc trong thư mục gốc mã nguồn `app/` (đường dẫn dữ liệu `data/golden_dataset.csv`, `data/cache/`, `data/chroma_db/` tính từ `app/`).
- Không dùng OpenAI API cho `Ragas`; dùng `GEMINI_API_KEY`, `GROQ_API_KEY`, `HF_TOKEN` từ `src.config.get_settings()`.
- Không thay đổi dữ liệu gốc trong `ChromaDB` khi chạy thực nghiệm; chỉ đọc chunks để dựng index so sánh công bằng.
- Mọi lời gọi API free-tier phải có xử lý fallback model (theo `scripts/test_llm_connections.py`) và giãn cách request (`sleep_seconds`).

## Trọng tâm rà soát lỗi (Review Focus)
- Truyền `method` hoặc `llm_name` không hợp lệ -> raise `ValueError` rõ ràng kèm danh sách giá trị hỗ trợ.
- `ChromaDB` đang rỗng (chưa ingest) -> báo lỗi/cảnh báo rõ ràng, không chia cho 0 khi tính `hit_rate` hoặc `avg_latency`.
- So khớp `source_file` và `page_number` giữa `golden_dataset.csv` và `metadata` của ChromaDB -> chuẩn hóa tên file (chỉ lấy basename, lowercase) và ép kiểu `int` an toàn cho số trang.
- Gặp lỗi rate-limit (429) hoặc lỗi mạng ở 1 câu hỏi khi chạy `G2-02` -> không làm crash toàn bộ ma trận, ghi nhận trạng thái lỗi và tiếp tục câu kế tiếp.
- MLflow server chưa bật (`localhost:5000`) -> khi `log_mlflow=True` nhưng kết nối thất bại, log cảnh báo và vẫn xuất file CSV kết quả cục bộ thay vì mất toàn bộ dữ liệu thực nghiệm.

---

### Task 1 (`G2-01A`): Xây dựng 4 bộ tìm kiếm thống nhất trong `app/src/retrieval/retrievers.py`

**Files:**
- Modify: `app/src/retrieval/retrievers.py`
- Create: `app/tests/test_retrievers.py`

**Interfaces:**
- Consumes: `src.ingestion.vector_store.get_chroma_client`, `get_collection`, `src.config.get_settings`
- Produces:
  - `SUPPORTED_METHODS = ("bm25", "vietnamese_bi_encoder", "bge_m3", "google_embedding")`
  - `load_corpus_chunks() -> tuple[list[str], list[str], list[dict[str, Any]]]`
  - `retrieve_documents(query: str, method: str = "google_embedding", top_k: int = 5) -> list[dict[str, Any]]`

- [ ] **Step 1: Viết failing test trong `app/tests/test_retrievers.py`**
  - Test `retrieve_documents` với `method="invalid"` phải raise `ValueError`.
  - Test `retrieve_documents` với `method="bm25"` trên corpus giả (mock `load_corpus_chunks`): kiểm tra trả về đúng `top_k` phần tử, có đủ khóa `id`, `text`, `metadata`, `score`, và đoạn chứa từ khóa khớp đứng đầu.
  - Test `retrieve_documents` với `method="vietnamese_bi_encoder"` và `method="google_embedding"` (mock `SentenceTransformer` và `genai.Client.models.embed_content`) + kiểm tra cơ chế đọc/ghi cache `.npz` hoạt động đúng.

- [ ] **Step 2: Chạy test để xác nhận fail**
  - Lệnh (tại `app/`): `pytest tests/test_retrievers.py -v`
  - Kỳ vọng: FAIL (`NotImplementedError` hoặc `ImportError`).

- [ ] **Step 3: Triển khai `app/src/retrieval/retrievers.py`**
  - Cài đặt `load_corpus_chunks()` đọc toàn bộ `(ids, documents, metadatas)` từ ChromaDB.
  - Cài đặt 4 retriever:
    1. `_retrieve_bm25`: tách từ tiếng Việt đơn giản, dùng `BM25Okapi` chấm điểm và lấy top-k.
    2. `_retrieve_sentence_transformer`: dùng `SentenceTransformer` (`bkai-foundation-models/vietnamese-bi-encoder` và `BAAI/bge-m3`), tính cosine similarity và cache ma trận vector ra `data/cache/`.
    3. `_retrieve_google_embedding`: gọi `genai.Client.models.embed_content` (fallback `gemini-embedding-001` -> `text-embedding-004`) theo batch, cache vector ra `data/cache/emb_google.npz`.
  - Chuẩn hóa đầu ra: `{"id": ..., "text": ..., "metadata": ..., "score": float}`.

- [ ] **Step 4: Chạy test để xác nhận pass**
  - Lệnh: `pytest tests/test_retrievers.py -v`
  - Kỳ vọng: PASS 100%.

---

### Task 2 (`G2-01B`): Script thực nghiệm Bước 1 — So sánh 4 phương pháp tìm kiếm (`app/src/evaluation/eval_retrieval.py`)

**Files:**
- Modify: `app/src/evaluation/eval_retrieval.py`
- Create: `app/tests/test_eval_clo1.py`

**Interfaces:**
- Consumes: `src.retrieval.retrievers.retrieve_documents`, `SUPPORTED_METHODS`, `data/golden_dataset.csv`, `mlflow`
- Produces:
  - `compute_retrieval_metrics(retrieved: list[dict[str, Any]], source_file: str, page_number: int | str) -> dict[str, float]`
  - `evaluate_retrievers(methods: tuple[str, ...] = SUPPORTED_METHODS, top_ks: tuple[int, ...] = (3, 5), dataset_path: Path | None = None, output_csv: Path | None = None, log_mlflow: bool = True, limit: int | None = None) -> pd.DataFrame`
  - `main(argv: list[str] | None = None) -> int`

- [ ] **Step 1: Viết failing test cho Bước 1 trong `app/tests/test_eval_clo1.py`**
  - Test `compute_retrieval_metrics`: trường hợp hit ở vị trí 1 (`hit=1.0`, `mrr=1.0`), hit ở vị trí 3 (`hit=1.0`, `mrr=1/3`), không hit (`hit=0.0`, `mrr=0.0`), và chuẩn hóa tên file + ép kiểu `page_number`.
  - Test `evaluate_retrievers` với mock `retrieve_documents` và mock `mlflow`: kiểm tra trả về `DataFrame` đủ cột (`method`, `top_k`, `hit_rate`, `mrr`, `precision`, `avg_latency_ms`), xuất được file CSV và gọi `mlflow.log_metrics`.

- [ ] **Step 2: Chạy test để xác nhận fail**
  - Lệnh: `pytest tests/test_eval_clo1.py -k "retrieval or retriever" -v`
  - Kỳ vọng: FAIL (`NotImplementedError` / `ImportError`).

- [ ] **Step 3: Triển khai `app/src/evaluation/eval_retrieval.py`**
  - Đọc `data/golden_dataset.csv` (hỗ trợ `--limit` để test nhanh).
  - Lặp qua từng `(method, top_k)` với `top_k in (3, 5)`: đo `time.perf_counter()` cho mỗi câu, tính trung bình `hit_rate`, `mrr`, `precision`, `avg_latency_ms`.
  - Log từng cặp `(method, top_k)` thành 1 MLflow run trong experiment `PTIT-RAG-Evaluation` (có `try/except` an toàn nếu MLflow server chưa chạy).
  - Lưu bảng tổng hợp ra `data/eval_retrieval_results.csv` và in bảng xếp hạng ra console.
  - Thêm `argparse` CLI (`--methods`, `--top-k`, `--limit`, `--no-mlflow`).

- [ ] **Step 4: Chạy test để xác nhận pass**
  - Lệnh: `pytest tests/test_eval_clo1.py -k "retrieval or retriever" -v`
  - Kỳ vọng: PASS.

---

### Task 3 (`G2-02`): Script thực nghiệm Bước 2 — Đánh giá 3 LLM bằng Ragas (`app/src/evaluation/eval_ragas.py`)

**Files:**
- Modify: `app/src/evaluation/eval_ragas.py`
- Modify: `app/tests/test_eval_clo1.py`

**Interfaces:**
- Consumes: `src.retrieval.retrievers.retrieve_documents`, `src.rag_baseline.load_system_prompt`, `format_context`, `google.genai`, `groq.Groq`, `ragas`, `mlflow`
- Produces:
  - `SUPPORTED_LLMS = ("gemini", "llama3", "mistral")`
  - `generate_answer_with_llm(question: str, context: str, llm_name: str) -> tuple[str, float]`
  - `run_ragas_scoring(samples: list[dict[str, Any]]) -> dict[str, float]`
  - `evaluate_rag_matrix(retrievers: tuple[str, ...] = ("bge_m3",), llms: tuple[str, ...] = SUPPORTED_LLMS, top_k: int = 5, sleep_seconds: float = 2.0, limit: int | None = None, log_mlflow: bool = True, output_csv: Path | None = None) -> pd.DataFrame`
  - `main(argv: list[str] | None = None) -> int`

- [ ] **Step 1: Viết failing test cho Bước 2 trong `app/tests/test_eval_clo1.py`**
  - Test `generate_answer_with_llm` cho cả 3 LLM (`gemini`, `llama3`, `mistral`) với mock SDK (`genai.Client`, `Groq`), kiểm tra trả về `(answer_text, latency_ms)` và raise `ValueError` nếu `llm_name` không hợp lệ.
  - Test `evaluate_rag_matrix` với mock `retrieve_documents`, mock `generate_answer_with_llm`, mock `run_ragas_scoring`, và mock `mlflow`: kiểm tra `DataFrame` tổng hợp có đủ 4 chỉ số Ragas (`faithfulness`, `answer_relevancy`, `context_precision`, `context_recall`) + `avg_retrieval_ms`, `avg_llm_ms`, `avg_total_ms`, xuất file `eval_ragas_summary.csv` và log lên MLflow.

- [ ] **Step 2: Chạy test để xác nhận fail**
  - Lệnh: `pytest tests/test_eval_clo1.py -v`
  - Kỳ vọng: FAIL (`ImportError` / `NotImplementedError`).

- [ ] **Step 3: Triển khai `app/src/evaluation/eval_ragas.py`**
  - Cài đặt `generate_answer_with_llm` hỗ trợ:
    - `gemini`: qua `google-genai` (fallback `gemini-3.5-flash` -> `gemini-3.5-flash-lite` -> `gemini-2.5-flash`).
    - `llama3`: qua `Groq` (`llama-3.1-8b-instant` / `llama-3.3-70b-versatile`).
    - `mistral`: qua `Groq` (`mistral-saba-24b` / `mixtral-8x7b-32768`) hoặc `HuggingFace InferenceClient`.
  - Cài đặt `run_ragas_scoring` cấu hình `ragas.evaluate` với 4 metric (`faithfulness`, `answer_relevancy`, `context_precision`, `context_recall`) dùng Gemini làm judge LLM và `SentenceTransformer` / `Google Embedding` làm judge embeddings (không dùng OpenAI).
  - Cài đặt `evaluate_rag_matrix` chạy từng cặp `(retriever, llm)`, có `time.sleep(sleep_seconds)` giữa các câu, lưu bảng tổng hợp ra `data/eval_ragas_summary.csv` và log lên MLflow.
  - Thêm `argparse` CLI (`--retrievers`, `--llms`, `--top-k`, `--sleep`, `--limit`, `--no-mlflow`).

- [ ] **Step 4: Chạy test để xác nhận pass**
  - Lệnh: `pytest tests/test_eval_clo1.py tests/test_retrievers.py -v`
  - Kỳ vọng: PASS 100%.

---

### Task 4: Kiểm thử tổng thể & Cập nhật Báo cáo tổng hợp dạng bảng

**Files:**
- Modify: `docs/superpowers/reports/2027-01-01-g1-09-summary-report.md`

- [ ] **Step 1: Kiểm tra lint & unit test toàn bộ**
  - Lệnh: `ruff check src backend tests`
  - Lệnh: `pytest tests/test_retrievers.py tests/test_eval_clo1.py tests/test_rag_baseline.py -v`
  - Kỳ vọng: `All checks passed!` và toàn bộ test PASS.

- [ ] **Step 2: Chạy thử nghiệm thực tế (smoke test với `--limit 3`)**
  - Chạy `python -m src.evaluation.eval_retrieval --limit 3 --no-mlflow` để xác nhận 4 retriever chạy thông suốt trên dữ liệu thật.
  - Chạy `python -m src.evaluation.eval_ragas --retrievers bm25 --llms gemini --limit 3 --no-mlflow` để xác nhận pipeline Ragas hoạt động thông suốt trước khi chạy full 30+ câu và log lên MLflow UI.

- [ ] **Step 3: Cập nhật báo cáo tổng hợp dạng bảng**
  - Cập nhật trạng thái `G2-01` và `G2-02` trong [2027-01-01-g1-09-summary-report.md](file:///d:/Giao-trinh-PTIT/PTHTTM/Project_AI-Assistants_Based-Document/docs/superpowers/reports/2027-01-01-g1-09-summary-report.md) thành **Hoàn thành**, bổ sung các file thay đổi, kết quả thực nghiệm (`Hit Rate`, `MRR`, `Ragas`, `Latency`) và cấu hình tối ưu đã chốt cho `G2-04`.
