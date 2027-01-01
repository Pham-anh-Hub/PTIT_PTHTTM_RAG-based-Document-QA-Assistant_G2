# Spec triển khai G1-09: Luồng RAG Baseline Streaming (CLI)

**Ngày:** 2027-01-01  
**Phạm vi:** `G1-09` — Xây dựng & Chạy thử luồng hỏi đáp cơ bản (`app/src/rag_baseline.py`)  
**Trạng thái:** Đã chốt hướng triển khai (Hướng 1)

---

## 1. Mục tiêu & Lý do (Intent & Why)
`G1-09` là bước "nối dây chạy thử lần đầu" để kiểm chứng toàn bộ các mảnh ghép của Giai đoạn 1 (`ChromaDB` + `Gemini API key` + `Prompt v1`) hoạt động thông suốt end-to-end trước khi nhóm bước vào thực nghiệm mô hình (`CLO1`) và phát triển Backend/Frontend (`CLO2`).

Bổ sung **streaming output** ngay ở bước baseline giúp:
- Quan sát được tốc độ phản hồi thực tế (thời gian ra token đầu tiên — TTFT) thay vì chờ toàn bộ câu trả lời.
- Tái sử dụng trực tiếp tư duy generator streaming khi mở rộng lên FastAPI ở Giai đoạn 2.

---

## 2. Phạm vi (Goals, Non-goals, Anti-goals)
- **Goals:**
  - Truy vấn `ChromaDB` (`top_k=4`) thông qua `src.ingestion.vector_store.query_collection`.
  - Nạp `prompts/system_prompt_v1.yaml` (có fallback mặc định nếu thiếu file) và ghép context kèm thông tin nguồn `[Tên file - Trang X]`.
  - Gọi `Gemini 2.5 Flash` qua SDK `google-genai` (`client.models.generate_content_stream`) để trả về từng đoạn text theo dạng stream.
  - Hỗ trợ 2 chế độ CLI: hỏi đáp tương tác từ bàn phím và chạy kiểm thử nhanh `--eval-sample 5` trên `data/golden_dataset.csv`.
  - Có unit test (mock `ChromaDB` và `google-genai`) để đảm bảo logic ghép context, streaming và xử lý lỗi chạy ổn định.
- **Non-goals:**
  - Chưa tối ưu retriever (BM25/BGE-M3/Hybrid) hay đánh giá Ragas (thuộc `G2-01`, `G2-02`).
  - Chưa tích hợp MLflow tracking/monitoring hoặc FastAPI SSE (thuộc `G2-03`, `G2-04`, `G2-06`).
- **Anti-goals:**
  - Không thêm dependency nặng như LangChain chỉ để bọc lời gọi Gemini.
  - Không để chương trình crash thô khi thiếu `GEMINI_API_KEY` hoặc collection ChromaDB đang rỗng.

---

## 3. Ràng buộc kỹ thuật (Constraints)
- Tuân thủ cấu trúc repo hiện tại trong `app/`:
  - Cấu hình đọc qua `src.config.get_settings()` (`gemini_api_key`, `chroma_collection`).
  - Truy vấn vector qua `src.ingestion.vector_store` (`get_chroma_client`, `get_collection`, `query_collection`).
  - SDK LLM dùng `google-genai` (`from google import genai`), model `gemini-2.5-flash`, `top_k=4`.
  - Định dạng trích dẫn bắt buộc trong context và prompt: `[Tên file - Trang X]`.

---

## 4. Các hướng tiếp cận đã cân nhắc (Approaches)
1. **Hướng 1 — Generator Streaming thuần (`Iterator[str]`) [ĐÃ CHỌN]:**
   - `stream_baseline(question, top_k=4) -> Iterator[str]` yield trực tiếp từng chunk text từ Gemini; `run_baseline(question) -> str` gom lại từ `stream_baseline` để giữ tương thích ngược.
   - *Lý do chọn:* Gọn nhẹ, không dư thừa độ phức tạp cho script CLI kiểm chứng đầu cuối, không thêm thư viện ngoài.
2. **Hướng 2 — Event Streaming có cấu trúc (`Iterator[dict]`):**
   - Yield các event phân loại (`sources`, `chunk`, `error`). Tiện cho SSE của FastAPI sau này nhưng hơi phức tạp quá mức cần thiết cho `G1-09`.

---

## 5. Thiết kế chi tiết & Các bước triển khai

### Bước 1: Chuẩn bị helper nạp Prompt & định dạng Context (`app/src/rag_baseline.py`)
1. `load_system_prompt(prompt_path: Path | None = None) -> str`:
   - Đọc `prompts/system_prompt_v1.yaml` (dùng `yaml.safe_load`, lấy khóa `system_prompt`).
   - Nếu file không tồn tại hoặc lỗi đọc, fallback về chuỗi System Prompt v1 mặc định (yêu cầu trả lời tiếng Việt dựa trên context và trích dẫn `[Tên file - Trang X]`).
2. `format_context(results: list[dict[str, Any]]) -> str`:
   - Với mỗi đoạn kết quả từ `query_collection`, lấy `source` (hoặc `source_file` / `filename`, fallback `"unknown"`) và `page` (hoặc `page_number`, fallback `"?"`) từ `metadata`.
   - Định dạng mỗi đoạn thành `[Tên file - Trang X]\n<nội dung đoạn>` và nối với nhau rõ ràng để LLM dễ trích dẫn.

### Bước 2: Xây dựng luồng Streaming & Wrapper (`app/src/rag_baseline.py`)
1. `stream_baseline(question: str, top_k: int = 4) -> Iterator[str]`:
   - Kiểm tra `question.strip()`: nếu rỗng thì raise `ValueError` hoặc yield thông báo nhắc nhập câu hỏi.
   - Kiểm tra `settings.gemini_api_key`: nếu rỗng thì yield thông báo lỗi rõ ràng (`Thiếu GEMINI_API_KEY tại .env`) và return.
   - Truy vấn `query_collection(question, top_k=top_k)`: nếu kết quả rỗng thì yield thông báo chưa có dữ liệu trong ChromaDB và return.
   - Ghép `system_prompt` + `context` + `question`, khởi tạo `genai.Client(api_key=settings.gemini_api_key)` và gọi `client.models.generate_content_stream(model="gemini-2.5-flash", contents=...)`.
   - Lặp qua stream, với mỗi chunk có `chunk.text`, `yield chunk.text`.
2. `run_baseline(question: str, top_k: int = 4) -> str`:
   - Gọi `"".join(stream_baseline(question, top_k=top_k))` để tương thích với các caller cần nhận chuỗi hoàn chỉnh.

### Bước 3: Hoàn thiện giao diện CLI (`app/src/rag_baseline.py`)
Dùng `argparse` với 2 chế độ:
1. **Chế độ tương tác (mặc định):** `python -m src.rag_baseline`
   - Vòng lặp nhập câu hỏi từ bàn phím (gõ `exit` hoặc `quit` để thoát).
   - In câu trả lời theo dạng stream: `print(chunk, end="", flush=True)`.
2. **Chế độ chạy mẫu kiểm thử:** `python -m src.rag_baseline --eval-sample 5`
   - Đọc `N` dòng đầu từ `data/golden_dataset.csv` (`csv.DictReader`).
   - Với mỗi câu: in `[id] question`, stream câu trả lời ra màn hình, sau đó in `ground_truth` và `source_file` (trang `page_number`) để đối chiếu trực tiếp.

### Bước 4: Viết Unit Test (`app/tests/test_rag_baseline.py`)
- Test `format_context`: đảm bảo tạo đúng nhãn `[Tên file - Trang X]` từ metadata.
- Test `stream_baseline` khi thiếu `gemini_api_key` và khi ChromaDB trả về rỗng.
- Test `stream_baseline` và `run_baseline` với mock `query_collection` + mock `genai.Client.models.generate_content_stream` trả về nhiều chunk, xác nhận output stream đúng thứ tự và nối chuỗi chính xác.

### Bước 5: Chạy kiểm tra & Nghiệm thu
1. Chạy `pytest tests/test_rag_baseline.py` để xác nhận toàn bộ unit test pass.
2. Chạy thực tế `python -m src.rag_baseline --eval-sample 5` (trong môi trường đã có `.env` và `data/chroma_db`) để xác nhận luồng stream hoạt động trơn tru và trích dẫn đúng `[Tên file - Trang X]`.
