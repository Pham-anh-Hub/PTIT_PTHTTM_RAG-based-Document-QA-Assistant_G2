# RAG-based Document QA Assistant Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and containerize a Vietnamese RAG-based Document QA Assistant over PTIT student documents (`Document_Files/`), complete with a data cleaning/ingestion pipeline, 2-stage CLO1 evaluation (`Ragas` + `MLflow`), `FastAPI` + `React (Vite)` app, `docker-compose.yml`, and `GitHub Actions` CI.

**Architecture:** Offline notebooks (`01_eda_clean.ipynb`, `02_clo1_eval.ipynb`) audit the 25+ PDF/DOCX files and run 2-stage CLO1 benchmarks (4 retrievers/embeddings × 3 free-tier LLMs via Gemini & Groq) logged to MLflow. Production runs as 4 Docker Compose services (`backend`, `frontend`, `chromadb`, `mlflow`) with stateless single-turn `/chat`, versioned YAML/MLflow prompts, and JSONL query telemetry.

**Tech Stack:** Python 3.11, LangChain, PyMuPDF (`fitz`), `python-docx`, `rank_bm25`, `sentence-transformers`, `google-genai`, `groq`, `ragas`, `mlflow`, `chromadb`, `fastapi`, React (Vite + Tailwind CSS), `pytest`, `ruff`, Docker Compose, GitHub Actions.

**Spec:** [2026-12-28-rag-qa-assistant-design.md](file:///d:/Giáo%20trình%20PTIT/PTHTTM/Project_AI-Assistants_Based-Document/docs/superpowers/specs/2026-12-28-rag-qa-assistant-design.md)

## Global Constraints
- 3 team members, 8-day timeline, local `docker compose up` demo with live React UI.
- Free-tier APIs only (Google Gemini API, Groq API, HuggingFace); no paid OpenAI APIs, no paid cloud GPU.
- Production `backend` Docker image must stay lightweight (API embedding or lightweight HF model; heavy `BGE-M3` runs in Colab/offline CLO1 notebook only).
- Stateless single-turn `/chat` endpoint returning answer + citations (`source`, `page`, `snippet`) + latency.
- MLflow used for CLO1 tracking & Prompt Registry with local YAML prompt fallback so `docker compose up` works out of the box.

## Review Focus
- **Scanned or image-only PDFs in `Document_Files/`:** `loader.py` must detect pages with near-zero extracted text and flag/skip them cleanly rather than indexing empty/garbage chunks.
- **Vietnamese Unicode decomposed (NFD) vs composed (NFC) text:** `cleaner.py` must normalize all extracted text to `NFC` so Vietnamese diacritics match during BM25/embedding retrieval.
- **DOCX forms with tables (`Document_Files/.../MẪU ĐƠN/*.docx`):** `loader.py` must extract both `doc.paragraphs` and `doc.tables` text so form fields are not silently dropped.
- **Free-tier API rate limits (RPM/TPM) during Ragas evaluation:** `src/eval/run_eval.py` must enforce configurable inter-request sleep/retry backoff so 30–40 question evals do not crash mid-run.
- **Empty MLflow store on fresh `docker compose up`:** `PromptLoader` in `backend` must fall back to `prompts/system_prompt_v1.yaml` when MLflow has no registered prompt yet.

---

### Task 1: Project Scaffolding & Configuration

**Files:**
- Create: `requirements.txt`
- Create: `.env.example`
- Create: `.gitignore`
- Create: `src/__init__.py`
- Create: `src/config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces: `Settings` class & `get_settings() -> Settings` in `src/config.py` with fields `gemini_api_key`, `groq_api_key`, `chroma_host`, `chroma_port`, `mlflow_tracking_uri`, `collection_name`, `chunk_size`, `chunk_overlap`, `top_k`.

- [ ] **Step 1: Write the failing test**

```python
from src.config import get_settings


def test_default_settings():
    settings = get_settings()
    assert settings.collection_name == "ptit_docs"
    assert settings.chunk_size == 900
    assert settings.chunk_overlap == 150
    assert settings.top_k == 5
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_config.py::test_default_settings -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src'`

- [ ] **Step 3: Implement `requirements.txt`, `.env.example`, `.gitignore`, and `src/config.py`**

Use `pydantic-settings` (`BaseSettings`) in `src/config.py` loading from `.env` with sensible defaults for local & Docker networking (`chroma_host="localhost"`, `chroma_port=8001`, `mlflow_tracking_uri="http://localhost:5000"`, `collection_name="ptit_docs"`, `chunk_size=900`, `chunk_overlap=150`, `top_k=5`).

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_config.py::test_default_settings -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add requirements.txt .env.example .gitignore src/__init__.py src/config.py tests/test_config.py
git commit -m "chore: scaffold project structure and settings"
```

---

### Task 2: Document Loader, Vietnamese Cleaner & Metadata Extraction

**Files:**
- Create: `src/ingestion/__init__.py`
- Create: `src/ingestion/loader.py`
- Create: `src/ingestion/cleaner.py`
- Create: `notebooks/01_eda_clean.ipynb`
- Test: `tests/test_ingestion_clean.py`

**Interfaces:**
- Produces: `RawDocument(text: str, metadata: dict[str, Any])` dataclass; `load_pdf(path: Path) -> list[RawDocument]`; `load_docx(path: Path) -> list[RawDocument]`; `load_directory(root: Path) -> tuple[list[RawDocument], list[str]]` (returns docs + list of flagged/unreadable files); `clean_text(text: str) -> str` (NFC normalization, whitespace/control-char cleanup).

- [ ] **Step 1: Write the failing tests (covering NFC normalization, DOCX tables, and scanned PDF detection)**

```python
import unicodedata
from pathlib import Path
import docx
import fitz
from src.ingestion.cleaner import clean_text
from src.ingestion.loader import load_docx, load_pdf


def test_clean_text_normalizes_to_nfc_and_collapses_whitespace():
    nfd = unicodedata.normalize("NFD", "Quy chế\x00   đào  tạo\n\n\nPTIT")
    cleaned = clean_text(nfd)
    assert unicodedata.is_normalized("NFC", cleaned)
    assert cleaned == "Quy chế đào tạo\n\nPTIT"


def test_load_docx_extracts_paragraphs_and_tables(tmp_path: Path):
    p = tmp_path / "form.docx"
    doc = docx.Document()
    doc.add_paragraph("Đơn xin cấp bảng điểm")
    table = doc.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Họ tên"
    table.cell(0, 1).text = "Nguyễn Văn A"
    doc.save(p)

    docs = load_docx(p)
    assert len(docs) == 1
    assert "Đơn xin cấp bảng điểm" in docs[0].text
    assert "Họ tên" in docs[0].text
    assert docs[0].metadata["doc_type"] == "docx"


def test_load_pdf_flags_empty_scanned_page(tmp_path: Path):
    p = tmp_path / "empty_scan.pdf"
    pdf = fitz.open()
    pdf.new_page()
    pdf.save(p)
    pdf.close()

    docs = load_pdf(p)
    assert docs == []
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_ingestion_clean.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `clean_text` in `src/ingestion/cleaner.py` and `load_pdf`, `load_docx`, `load_directory` in `src/ingestion/loader.py`**

`clean_text` strips null/control chars, normalizes to `NFC`, collapses horizontal spaces, and limits consecutive newlines to `\n\n`. `load_pdf` uses `fitz.open` per page, skips pages with `< 20` cleaned chars, and records `source`, `category` (parent folder), `page`, `doc_type="pdf"`. `load_docx` extracts paragraphs and table rows joined cleanly. Create `notebooks/01_eda_clean.ipynb` to audit `Document_Files/`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_ingestion_clean.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/ingestion/ notebooks/01_eda_clean.ipynb tests/test_ingestion_clean.py
git commit -m "feat: add PDF/DOCX loader, Vietnamese NFC cleaner, and EDA notebook"
```

---

### Task 3: Chunker & ChromaDB Ingestion Pipeline

**Files:**
- Create: `src/ingestion/chunker.py`
- Create: `src/ingestion/ingest.py`
- Test: `tests/test_chunker_ingest.py`

**Interfaces:**
- Consumes: `RawDocument`, `load_directory`, `get_settings`
- Produces: `chunk_documents(docs: list[RawDocument], chunk_size: int, chunk_overlap: int) -> list[dict[str, Any]]` (each item has `id`, `text`, `metadata`); `ingest_directory(root: Path, collection_name: str) -> int` (returns indexed chunk count).

- [ ] **Step 1: Write the failing test**

```python
from src.ingestion.chunker import chunk_documents
from src.ingestion.loader import RawDocument


def test_chunk_documents_preserves_metadata_and_deterministic_ids():
    docs = [RawDocument(text="A " * 600, metadata={"source": "a.pdf", "page": 1})]
    chunks = chunk_documents(docs, chunk_size=500, chunk_overlap=100)
    assert len(chunks) >= 2
    assert all(c["metadata"]["source"] == "a.pdf" for c in chunks)
    assert len({c["id"] for c in chunks}) == len(chunks)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_chunker_ingest.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `chunk_documents` in `src/ingestion/chunker.py` and `ingest_directory` in `src/ingestion/ingest.py`**

Use `RecursiveCharacterTextSplitter` with separators `["\n\n", "\n", ". ", " ", ""]`. `ingest.py` supports CLI execution (`python -m src.ingestion.ingest`) and connects to ChromaDB (`HttpClient` when `chroma_host != "local"` or `PersistentClient` for local dev) using `GoogleGenerativeAIEmbeddings` (`text-embedding-004`) or configured embedding provider.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_chunker_ingest.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/ingestion/chunker.py src/ingestion/ingest.py tests/test_chunker_ingest.py
git commit -m "feat: add text chunker and ChromaDB ingestion pipeline"
```

---

### Task 4: Golden Dataset & 2-Stage CLO1 Evaluation Harness (Ragas + MLflow)

**Files:**
- Create: `data/golden_dataset.json`
- Create: `src/eval/__init__.py`
- Create: `src/eval/llm_clients.py`
- Create: `src/eval/run_eval.py`
- Create: `notebooks/02_clo1_eval.ipynb`
- Test: `tests/test_eval_harness.py`

**Interfaces:**
- Produces: `get_llm(provider: str, model_name: str)` supporting `"gemini"` and `"groq"`; `evaluate_rag_run(dataset_path: Path, retriever_name: str, llm_name: str, sleep_seconds: float = 2.0) -> dict[str, float]` logging metrics (`faithfulness`, `answer_relevancy`, `context_precision`, `context_recall`, `avg_latency_s`) to MLflow.

- [ ] **Step 1: Write the failing test (mocking external LLM/Ragas calls and validating dataset schema)**

```python
import json
from pathlib import Path
from src.eval.run_eval import load_golden_dataset


def test_load_golden_dataset_validates_required_keys(tmp_path: Path):
    sample = [
        {
            "question": "Điều kiện làm đồ án tốt nghiệp là gì?",
            "ground_truth": "Sinh viên phải tích lũy đủ số tín chỉ theo quy định.",
            "reference_doc": "3185QD_2025.pdf",
        }
    ]
    p = tmp_path / "golden.json"
    p.write_text(json.dumps(sample, ensure_ascii=False), encoding="utf-8")
    loaded = load_golden_dataset(p)
    assert len(loaded) == 1
    assert set(loaded[0].keys()) >= {"question", "ground_truth", "reference_doc"}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_eval_harness.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `src/eval/llm_clients.py`, `src/eval/run_eval.py`, `notebooks/02_clo1_eval.ipynb`, and seed `data/golden_dataset.json`**

`run_eval.py` implements Stage 1 (BM25 + Dense embeddings) and Stage 2 (Top retriever × Gemini/Llama3/Mistral) with `time.sleep(sleep_seconds)` and retry-on-429 backoff, logging params and metrics to MLflow.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_eval_harness.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add data/golden_dataset.json src/eval/ notebooks/02_clo1_eval.ipynb tests/test_eval_harness.py
git commit -m "feat: add 2-stage CLO1 Ragas + MLflow evaluation harness"
```

---

### Task 5: Prompt Registry, Telemetry & FastAPI Backend

**Files:**
- Create: `prompts/system_prompt_v1.yaml`
- Create: `src/api/__init__.py`
- Create: `src/api/prompts.py`
- Create: `src/api/rag_service.py`
- Create: `src/api/main.py`
- Test: `tests/test_api.py`

**Interfaces:**
- Consumes: `get_settings`, `get_llm`, `ingest_directory`
- Produces: `load_prompt_template(version: str = "v1") -> str` (tries MLflow Prompt Registry, falls back to `prompts/system_prompt_v1.yaml`); FastAPI `app` with `GET /health`, `POST /chat` (`{"question": str}` -> `{"answer": str, "citations": list[dict], "latency_s": float, "model": str}`), `POST /ingest`, `GET /metrics`.

- [ ] **Step 1: Write the failing test**

```python
from fastapi.testclient import TestClient
from src.api.main import app
from src.api.prompts import load_prompt_template


def test_prompt_fallback_loads_yaml():
    prompt = load_prompt_template("v1")
    assert "{context}" in prompt
    assert "{question}" in prompt


def test_health_endpoint():
    client = TestClient(app)
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_api.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `prompts/system_prompt_v1.yaml`, `src/api/prompts.py`, `src/api/rag_service.py`, and `src/api/main.py`**

`rag_service.py` queries ChromaDB top-k, formats the Vietnamese prompt instructing strict grounding with `[Tên tài liệu - Trang X]` citations, invokes the configured LLM, appends a JSONL record to `logs/queries.jsonl`, and returns the response.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_api.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add prompts/ src/api/ tests/test_api.py
git commit -m "feat: add FastAPI RAG backend, YAML/MLflow prompt loader, and telemetry"
```

---

### Task 6: React (Vite) Web Chatbot UI

**Files:**
- Create: `app/frontend/package.json`
- Create: `app/frontend/vite.config.ts`
- Create: `app/frontend/index.html`
- Create: `app/frontend/src/App.tsx`

**Interfaces:**
- Consumes: Backend HTTP endpoints (`POST /chat`, `POST /ingest`, `GET /health`, `GET /metrics`) configured via `VITE_BACKEND_URL` env var (default `http://localhost:8000`).

- [ ] **Step 1: Scaffold Vite + React + Tailwind in `app/frontend/`**

Build a clean React chat UI: sidebar with document upload (`.pdf`/`.docx` calling `POST /ingest`), active model/latency badge, and main chat area displaying answers with collapsible `Nguồn trích dẫn` (`source`, `page`, `snippet`).

- [ ] **Step 2: Verify lint & production build**

Run: `cd app/frontend && npm ci && npm run lint && npm run build`
Expected: Exit code 0 with `dist/` built cleanly

- [ ] **Step 3: Commit**

```bash
git add app/frontend/
git commit -m "feat: add React (Vite) web chatbot UI with citations and doc upload"
```

---

### Task 7: Docker Compose Stack & GitHub Actions CI/CD

**Files:**
- Create: `docker/Dockerfile.backend`
- Create: `docker/Dockerfile.frontend`
- Create: `docker-compose.yml`
- Create: `.github/workflows/ci.yml`

**Interfaces:**
- Produces: 4-service `docker-compose.yml` (`chromadb` on 8001:8000, `mlflow` on 5000, `backend` on 8000, `frontend` Nginx on 3000:80) with named volumes `chroma_data` and `mlflow_data`; CI workflow running `ruff check`, `pytest`, `npm run build`, and `docker compose build`.

- [ ] **Step 1: Create `docker/Dockerfile.backend`, `docker/Dockerfile.frontend` (multi-stage Node build + Nginx), `docker-compose.yml`, and `.github/workflows/ci.yml`**

Ensure `backend` depends on `chromadb` and `mlflow` (`mlflow` server started with `--host 0.0.0.0 --port 5000`), and `frontend` builds with `VITE_BACKEND_URL` pointing to the backend API.

- [ ] **Step 2: Verify Compose syntax and run full local test suite + linter**

Run: `ruff check src tests && pytest -v && docker compose config -q`
Expected: All tests PASS, `ruff` exits 0, `docker compose config -q` exits 0.

- [ ] **Step 3: Commit**

```bash
git add Dockerfile.backend Dockerfile.frontend docker-compose.yml .github/workflows/ci.yml
git commit -m "chore: add Docker Compose 4-service stack and GitHub Actions CI"
```
