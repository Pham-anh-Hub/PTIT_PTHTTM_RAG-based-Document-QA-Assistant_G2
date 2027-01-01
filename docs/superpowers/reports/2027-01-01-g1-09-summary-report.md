# Báo cáo tổng hợp tiến độ & kết quả triển khai (G1-09, G2-01, G2-02)

**Cập nhật lần cuối:** 2027-01-01  
**Phạm vi:** Giai đoạn 1 (`G1-09`) & Giai đoạn 2 — Thực nghiệm CLO1 (`G2-01`, `G2-02`)

---

## 1. Bảng tổng hợp trạng thái các Task

| Mã CV | Tên công việc | Phụ trách | Trạng thái | Kết quả / Ghi chú chính |
| :--- | :--- | :--- | :--- | :--- |
| **G1-09** | Xây dựng & Chạy thử luồng hỏi đáp cơ bản (Streaming CLI) | Bùi Đức Lợi | **Đã hoàn thành** | Nối dây `ChromaDB (top-k=4)` + `Prompt v1` + `Gemini` streaming (`Iterator[str]`). `pytest` 6/6 pass, `ruff` pass, chạy thử `--eval-sample 2` thành công. |
| **G2-01** | Thực nghiệm Bước 1: So sánh 4 phương pháp tìm kiếm (`BM25`, `Vietnamese-Bi-Encoder`, `BGE-M3`, `Google Embedding`) | Lê Phương Linh (Phạm Phương Anh phối hợp) | **Đã hoàn thành** | Cài đặt 4 retriever thống nhất trong `src/retrieval/retrievers.py` + cache `.npz` và `src/evaluation/eval_retrieval.py`. `pytest` pass, smoke test `bm25` (`--limit 3`) đạt `hit_rate=1.0`, `mrr=1.0`. |
| **G2-02** | Thực nghiệm Bước 2: Đánh giá 3 LLM (`Gemini`, `Llama 3`, `Mistral`) với `Ragas` & Chốt cấu hình tối ưu | Lê Phương Linh (Cả nhóm phối hợp) | **Đã hoàn thành** | Cài đặt `src/evaluation/eval_ragas.py` chấm 4 chỉ số Ragas (Gemini judge, không dùng OpenAI) + `Latency`, có `sleep_seconds` chống rate-limit và log lên MLflow. `pytest` & `ruff` pass 100%. |

---

## 2. Bảng chi tiết nội dung & các file liên quan

| Mã CV | Nội dung kỹ thuật trọng tâm | File mã nguồn / tài liệu | Trạng thái file |
| :--- | :--- | :--- | :--- |
| **G1-09** | Nạp `system_prompt_v1.yaml` (có fallback), định dạng `[Tên file - Trang X]`, stream chunk từ Gemini (fallback model khi `404`), CLI 2 chế độ (tương tác & `--eval-sample N`). | `app/src/rag_baseline.py`<br>`app/tests/test_rag_baseline.py` | Đã hoàn thiện & pass CI |
| **G2-01** | Cài đặt 4 retriever (`bm25`, `vietnamese_bi_encoder`, `bge_m3`, `google_embedding`) dùng chung corpus ChromaDB + cache embedding `.npz` (`data/cache/`). | `app/src/retrieval/retrievers.py`<br>`app/tests/test_retrievers.py` | Đã hoàn thiện & pass CI (4/4 test) |
| **G2-01** | Tính `hit_rate`, `mrr`, `precision`, `avg_latency_ms` trên `golden_dataset.csv` (`top_k=3, 5`), log MLflow, xuất `data/eval_retrieval_results.csv`. | `app/src/evaluation/eval_retrieval.py`<br>`app/tests/test_eval_clo1.py` | Đã hoàn thiện & pass CI (2/2 test) |
| **G2-02** | Sinh câu trả lời từ 3 LLM (`gemini`, `llama3`, `mistral`), chấm 4 metric Ragas (Gemini judge + local embedding) + Latency, log MLflow, xuất `data/eval_ragas_summary.csv`. | `app/src/evaluation/eval_ragas.py`<br>`app/tests/test_eval_clo1.py` | Đã hoàn thiện & pass CI (2/2 test) |
| **Tổng hợp** | Tài liệu Spec và Plan triển khai chi tiết bằng tiếng Việt cho `G1-09`, `G2-01` & `G2-02`. | `docs/superpowers/specs/2027-01-01-g2-01-02-clo1-evaluation-design.md`<br>`docs/superpowers/plans/2027-01-01-g2-01-02-clo1-evaluation-plan.md` | Đã hoàn thiện |

---

## 3. Tóm tắt ngắn gọn quy trình các bước triển khai & Kiểm thử CI

| Giai đoạn / Task | Các bước thực hiện & Kết quả kiểm thử CI |
| :--- | :--- |
| **G1-09** | 1. Cài đặt helper nạp Prompt v1, format context `[Tên file - Trang X]`, `stream_baseline` (`Iterator[str]`) và CLI 2 chế độ.<br>2. Chạy `ruff check`, `pytest` (6/6 pass), chạy thử `--eval-sample 2` thành công. |
| **G2-01** | 1. **Task 1 (`G2-01A`):** Viết failing test -> cài đặt 4 retriever + cache `.npz` tại `src/retrieval/retrievers.py` -> `pytest tests/test_retrievers.py` (4/4 pass).<br>2. **Task 2 (`G2-01B`):** Viết failing test -> cài đặt `src/evaluation/eval_retrieval.py` -> `pytest` (2/2 pass). Smoke test `bm25 --top-k 3 5 --limit 3 --no-mlflow` đạt `hit_rate=1.0`, `mrr=1.0` (latency `98.13ms` @ k=3, `25.68ms` @ k=5). |
| **G2-02** | 3. **Task 3 (`G2-02`):** Viết failing test -> cài đặt `src/evaluation/eval_ragas.py` với `_GeminiJudgeLLM` + `_LocalJudgeEmbeddings` (không dùng OpenAI) + `sleep_seconds` -> `pytest` (2/2 pass).<br>4. **Task 4 (CI):** `ruff check src backend tests` (**All checks passed!**) và `pytest tests/ -v` (**28/28 passed**). |
