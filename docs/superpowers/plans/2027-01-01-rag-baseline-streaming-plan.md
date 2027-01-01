# Kế hoạch triển khai G1-09: Luồng RAG Baseline Streaming (CLI)

> **Dành cho người/agent thực thi:** Áp dụng quy trình TDD từng bước theo `superpowers:executing-plans` hoặc `superpowers:subagent-driven-development`. Đánh dấu `[x]` khi hoàn thành từng bước.

**Mục tiêu:** Hoàn thiện luồng hỏi đáp RAG cơ bản dạng streaming qua CLI tại `app/src/rag_baseline.py` (kết nối `ChromaDB` + `Prompt v1` + `Gemini 2.5 Flash`) kèm unit test và báo cáo tổng hợp kết quả.

**Kiến trúc:** Dùng generator streaming thuần (`Iterator[str]`) gọi `genai.Client.models.generate_content_stream` trên ngữ cảnh top-4 truy vấn từ `src.ingestion.vector_store.query_collection`. Giữ wrapper `run_baseline` gom chuỗi để tương thích ngược, và cung cấp CLI 2 chế độ (tương tác nhập tay và `--eval-sample 5` đọc từ `data/golden_dataset.csv`).

**Tech Stack:** Python 3.10+, `google-genai`, `chromadb`, `pyyaml`, `pydantic-settings`, `pytest`.

**Spec:** [2027-01-01-rag-baseline-streaming-design.md](file:///d:/Giao-trinh-PTIT/PTHTTM/Project_AI-Assistants_Based-Document/docs/superpowers/specs/2027-01-01-rag-baseline-streaming-design.md)

## Ràng buộc toàn cục (Global Constraints)
- Làm việc trong thư mục gốc mã nguồn `app/` (mọi đường dẫn tương đối như `prompts/system_prompt_v1.yaml`, `data/golden_dataset.csv`, `data/chroma_db` tính từ `app/`).
- Không thêm thư viện ngoài mới (không dùng LangChain); dùng `google-genai` (`model="gemini-2.5-flash"`), `top_k=4`.
- Đọc cấu hình qua `src.config.get_settings()`, truy vấn vector qua `src.ingestion.vector_store.query_collection`.
- Định dạng trích dẫn trong context và prompt là `[Tên file - Trang X]`.

## Trọng tâm rà soát lỗi (Review Focus)
- Câu hỏi đầu vào rỗng hoặc chỉ chứa khoảng trắng -> trả thông báo rõ ràng (thân thiện) hoặc `ValueError`, không gọi API tốn quota.
- Thiếu `GEMINI_API_KEY` trong `.env` -> `stream_baseline` yield thông báo lỗi thân thiện (vì đang với vai trò như 1 người bạn, 1 người trợ lý thông tin), không crash thẳng.
- `ChromaDB` collection rỗng (chưa ingest dữ liệu) -> `stream_baseline` yield thông báo chưa có dữ liệu, không gửi context rỗng lên LLM.
- Chunk trả về từ Gemini có `chunk.text is None` hoặc rỗng -> bỏ qua an toàn, không yield `None`.
- Thiếu file `prompts/system_prompt_v1.yaml` -> fallback về System Prompt v1 mặc định thay vì `FileNotFoundError`.

---

### Task 1: Helper nạp System Prompt v1 & định dạng Context trích dẫn

**Files:**
- Modify: `app/src/rag_baseline.py`
- Test: `app/tests/test_rag_baseline.py`

**Interfaces:**
- Consumes: `prompts/system_prompt_v1.yaml`, kết quả `list[dict[str, Any]]` từ `src.ingestion.vector_store.query_collection`
- Produces:
  - `load_system_prompt(prompt_path: Path | None = None) -> str`
  - `format_context(results: list[dict[str, Any]]) -> str`

- [ ] **Step 1: Viết failing test cho `load_system_prompt` và `format_context` trong `app/tests/test_rag_baseline.py`**

```python
from pathlib import Path

from src.rag_baseline import format_context, load_system_prompt


def test_load_system_prompt_reads_yaml_and_falls_back(tmp_path: Path):
    prompt_file = tmp_path / "prompt.yaml"
    prompt_file.write_text('system_prompt: "Trả lời ngắn gọn [Tên file - Trang X]"', encoding="utf-8")
    assert "Trả lời ngắn gọn" in load_system_prompt(prompt_file)

    missing = tmp_path / "missing.yaml"
    fallback = load_system_prompt(missing)
    assert "[Tên file - Trang X]" in fallback


def test_format_context_includes_source_and_page():
    results = [
        {
            "id": "1",
            "text": "Sinh viên phải tham gia tối thiểu 80% số giờ lên lớp.",
            "metadata": {"source": "So tay sinh vien.pdf", "page": 12},
            "distance": 0.1,
        }
    ]
    ctx = format_context(results)
    assert "[So tay sinh vien.pdf - Trang 12]" in ctx
    assert "80% số giờ lên lớp" in ctx
```

- [ ] **Step 2: Chạy test để xác nhận fail**
  - Lệnh (tại `app/`): `pytest tests/test_rag_baseline.py -v`
  - Kỳ vọng: FAIL (`ImportError: cannot import name 'format_context'`).

- [ ] **Step 3: Triển khai `load_system_prompt` và `format_context` trong `app/src/rag_baseline.py`**
  - Dùng `yaml.safe_load` đọc `prompts/system_prompt_v1.yaml`, fallback về chuỗi prompt v1 mặc định nếu file không tồn tại hoặc lỗi.
  - Trong `format_context`, lấy tên file từ `metadata.get("source") or metadata.get("source_file") or metadata.get("filename") or "unknown"` và số trang từ `metadata.get("page") or metadata.get("page_number") or "?"`.

- [ ] **Step 4: Chạy test để xác nhận pass**
  - Lệnh: `pytest tests/test_rag_baseline.py -v`
  - Kỳ vọng: PASS.

---

### Task 2: Luồng Streaming RAG (`stream_baseline` & `run_baseline`)

**Files:**
- Modify: `app/src/rag_baseline.py`
- Test: `app/tests/test_rag_baseline.py`

**Interfaces:**
- Consumes: `load_system_prompt`, `format_context`, `src.config.get_settings`, `src.ingestion.vector_store.query_collection`, `google.genai.Client`
- Produces:
  - `stream_baseline(question: str, top_k: int = 4) -> Iterator[str]`
  - `run_baseline(question: str, top_k: int = 4) -> str`

- [ ] **Step 1: Viết failing test cho các trường hợp biên và luồng stream trong `app/tests/test_rag_baseline.py`**

```python
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from src.rag_baseline import run_baseline, stream_baseline


def test_stream_baseline_handles_empty_question_and_missing_key():
    assert "Vui lòng nhập câu hỏi" in "".join(stream_baseline("   "))

    empty_settings = SimpleNamespace(gemini_api_key="")
    with patch("src.rag_baseline.get_settings", return_value=empty_settings):
        msg = "".join(stream_baseline("Điều kiện dự thi là gì?"))
    assert "GEMINI_API_KEY" in msg


def test_stream_baseline_handles_empty_chromadb():
    fake_settings = SimpleNamespace(gemini_api_key="dummy-key")
    with (
        patch("src.rag_baseline.get_settings", return_value=fake_settings),
        patch("src.rag_baseline.query_collection", return_value=[]),
    ):
        msg = "".join(stream_baseline("Câu hỏi bất kỳ"))
    assert "Chưa có dữ liệu" in msg or "không tìm thấy" in msg.lower()


def test_stream_and_run_baseline_yields_gemini_chunks():
    fake_settings = SimpleNamespace(gemini_api_key="dummy-key")
    fake_docs = [
        {"id": "1", "text": "Học bổng loại khá 100%.", "metadata": {"source": "so_tay.pdf", "page": 5}}
    ]
    fake_client = MagicMock()
    fake_client.models.generate_content_stream.return_value = [
        SimpleNamespace(text="Theo tài liệu, "),
        SimpleNamespace(text=None),
        SimpleNamespace(text="học bổng loại khá là 100% [so_tay.pdf - Trang 5]."),
    ]

    with (
        patch("src.rag_baseline.get_settings", return_value=fake_settings),
        patch("src.rag_baseline.query_collection", return_value=fake_docs) as mock_query,
        patch("src.rag_baseline.genai.Client", return_value=fake_client),
    ):
        chunks = list(stream_baseline("Học bổng loại khá?", top_k=4))
        full = run_baseline("Học bổng loại khá?", top_k=4)

    mock_query.assert_called_with("Học bổng loại khá?", top_k=4)
    assert chunks == ["Theo tài liệu, ", "học bổng loại khá là 100% [so_tay.pdf - Trang 5]."]
    assert full == "Theo tài liệu, học bổng loại khá là 100% [so_tay.pdf - Trang 5]."
```

- [ ] **Step 2: Chạy test để xác nhận fail**
  - Lệnh: `pytest tests/test_rag_baseline.py -v`
  - Kỳ vọng: FAIL (`ImportError: cannot import name 'stream_baseline'`).

- [ ] **Step 3: Triển khai `stream_baseline` và cập nhật `run_baseline` trong `app/src/rag_baseline.py`**
  - Kiểm tra câu hỏi rỗng -> yield thông báo nhắc nhập câu hỏi và `return`.
  - Kiểm tra `get_settings().gemini_api_key` -> nếu rỗng thì yield thông báo thiếu `GEMINI_API_KEY` và `return`.
  - Gọi `query_collection(question, top_k=top_k)` -> nếu rỗng thì yield thông báo không tìm thấy tài liệu trong ChromaDB và `return`.
  - Tạo prompt gồm `system_prompt`, `context = format_context(docs)`, và `question`; gọi `genai.Client(api_key=...).models.generate_content_stream(model="gemini-2.5-flash", contents=prompt)` và yield từng `chunk.text` khác `None`/rỗng.
  - `run_baseline(question, top_k=4)` trả về `"".join(stream_baseline(question, top_k=top_k))`.

- [ ] **Step 4: Chạy test để xác nhận pass**
  - Lệnh: `pytest tests/test_rag_baseline.py -v`
  - Kỳ vọng: PASS toàn bộ.

---

### Task 3: Giao diện CLI 2 chế độ (Tương tác & `--eval-sample`)

**Files:**
- Modify: `app/src/rag_baseline.py`
- Test: `app/tests/test_rag_baseline.py`

**Interfaces:**
- Consumes: `stream_baseline`, `data/golden_dataset.csv`
- Produces:
  - `load_sample_questions(csv_path: Path, limit: int = 5) -> list[dict[str, str]]`
  - `main(argv: list[str] | None = None) -> int`

- [ ] **Step 1: Viết failing test cho `load_sample_questions` trong `app/tests/test_rag_baseline.py`**

```python
def test_load_sample_questions_limits_rows(tmp_path: Path):
    csv_file = tmp_path / "golden.csv"
    csv_file.write_text(
        "id,question,ground_truth,source_file,page_number\n"
        "Q01,Hỏi 1?,Đáp 1,a.pdf,1\n"
        "Q02,Hỏi 2?,Đáp 2,b.pdf,2\n"
        "Q03,Hỏi 3?,Đáp 3,c.pdf,3\n",
        encoding="utf-8",
    )
    rows = load_sample_questions(csv_file, limit=2)
    assert len(rows) == 2
    assert rows[0]["id"] == "Q01"
```

- [ ] **Step 2: Chạy test để xác nhận fail**
  - Lệnh: `pytest tests/test_rag_baseline.py -v`
  - Kỳ vọng: FAIL (`ImportError: cannot import name 'load_sample_questions'`).

- [ ] **Step 3: Triển khai `load_sample_questions` và `main` với `argparse` trong `app/src/rag_baseline.py`**
  - Hỗ trợ `--eval-sample N` (mặc định `None`): nếu có giá trị > 0, đọc `N` câu đầu từ `data/golden_dataset.csv`, in câu hỏi, stream từng chunk ra stdout (`print(chunk, end="", flush=True)`), rồi in `ground_truth` và `source_file` + `page_number` để đối chiếu.
  - Nếu không truyền `--eval-sample`: chạy vòng lặp nhập câu hỏi tương tác (`exit`/`quit` để thoát), stream câu trả lời ra màn hình.

- [ ] **Step 4: Chạy toàn bộ test**
  - Lệnh: `pytest tests/test_rag_baseline.py -v`
  - Kỳ vọng: PASS 100%.

---

### Task 4: Kiểm thử thực tế & Báo cáo tổng hợp kết quả

**Files:**
- Create: `docs/superpowers/reports/2027-01-01-g1-09-summary-report.md`

- [ ] **Step 1: Chạy kiểm thử thực tế & rà soát chất lượng mã nguồn**
  - Chạy `pytest tests/test_rag_baseline.py -v` (và `ruff check src/rag_baseline.py tests/test_rag_baseline.py` nếu có `ruff`).
  - Nếu `.env` có `GEMINI_API_KEY` hợp lệ và `data/chroma_db` đã nạp dữ liệu, chạy thử `python -m src.rag_baseline --eval-sample 5` để xác nhận stream chạy thực tế thông suốt.

- [ ] **Step 2: Viết báo cáo tổng hợp vào `docs/superpowers/reports/2027-01-01-g1-09-summary-report.md`**
  - Nội dung báo cáo cần ngắn gọn, rõ ràng theo đúng 4 mục:
    1. **Những gì đã hoàn thành:** Trạng thái `G1-09` (luồng RAG baseline streaming, CLI 2 chế độ, unit test & kết quả chạy thực tế).
    2. **Nội dung đã triển khai:** Mô tả ngắn gọn cơ chế `ChromaDB (top_k=4)` + `system_prompt_v1.yaml` + `Gemini 2.5 Flash` streaming (`Iterator[str]`).
    3. **Các file đã thay đổi / tạo mới:** Liệt kê đường dẫn cụ thể (`app/src/rag_baseline.py`, `app/tests/test_rag_baseline.py`, v.v.).
    4. **Tóm tắt các bước triển khai:** Liệt kê ngắn gọn từng bước đã thực hiện từ lúc chuẩn bị helper, streaming, CLI đến kiểm thử.
