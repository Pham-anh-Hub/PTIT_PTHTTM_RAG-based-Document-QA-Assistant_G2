# Báo cáo tổng hợp triển khai G1-09: Luồng RAG Baseline Streaming (CLI)

**Ngày hoàn thành:** 2027-01-01  
**Nhiệm vụ:** `G1-09` — Xây dựng & Chạy thử luồng hỏi đáp cơ bản (dạng streaming)

---

## 1. Những gì đã hoàn thành
- Hoàn thiện luồng hỏi đáp RAG end-to-end đầu tiên ở dạng CLI (`app/src/rag_baseline.py`), kết nối thông suốt **ChromaDB + System Prompt v1 + Gemini API (streaming)**.
- Bổ sung cơ chế **streaming output** (`Iterator[str]`) in từng đoạn câu trả lời ra terminal theo thời gian thực, đồng thời giữ hàm `run_baseline` để tương thích ngược.
- Hoàn thiện CLI hỗ trợ 2 chế độ:
  - Hỏi đáp tương tác từ bàn phím (`python -m src.rag_baseline`).
  - Chạy kiểm thử nhanh trên tập mẫu (`python -m src.rag_baseline --eval-sample N`).
- Viết bộ unit test đầy đủ (`app/tests/test_rag_baseline.py`): **6/6 test pass**, `ruff check` sạch lỗi, và đã chạy thử thực tế thành công với `python -m src.rag_baseline --eval-sample 2` (trả lời tiếng Việt kèm trích dẫn `[So tay sinh vien.pdf - Trang 31]`).

---

## 2. Nội dung đã triển khai
- **Nạp Prompt & Định dạng Context:** Đọc `prompts/system_prompt_v1.yaml` (có fallback mặc định nếu thiếu file); định dạng kết quả truy vấn `top_k=4` từ `query_collection` kèm nhãn `[Tên file - Trang X]`.
- **Luồng Streaming & Xử lý lỗi:**
  - `stream_baseline(question, top_k=4)` kiểm tra câu hỏi rỗng, thiếu `GEMINI_API_KEY`, ChromaDB rỗng trước khi gọi API.
  - Gọi `genai.Client.models.generate_content_stream` với danh sách model dự phòng `("gemini-2.5-flash", "gemini-3.5-flash", "gemini-3.5-flash-lite")` (tự động fallback khi model trả lỗi `404 NOT_FOUND`) và yield từng `chunk.text`.
- **CLI & Đối chiếu:** Chế độ `--eval-sample N` đọc `N` câu từ `data/golden_dataset.csv`, stream câu trả lời và in kèm `ground_truth`, `source_file`, `page_number` để đối chiếu chất lượng truy vấn baseline.

---

## 3. Các file đã thay đổi / tạo mới
| File | Trạng thái | Vai trò |
| :--- | :--- | :--- |
| `app/src/rag_baseline.py` | Sửa đổi | Triển khai `load_system_prompt`, `format_context`, `stream_baseline`, `run_baseline`, `load_sample_questions` và CLI `main` |
| `app/tests/test_rag_baseline.py` | Tạo mới | 6 unit test kiểm tra nạp prompt, định dạng context, xử lý biên, streaming mock SDK và đọc mẫu CSV |
| `docs/superpowers/specs/2027-01-01-rag-baseline-streaming-design.md` | Tạo mới | Tài liệu spec thiết kế `G1-09` |
| `docs/superpowers/plans/2027-01-01-rag-baseline-streaming-plan.md` | Tạo mới | Kế hoạch triển khai chi tiết theo TDD |
| `docs/superpowers/reports/2027-01-01-g1-09-summary-report.md` | Tạo mới | Báo cáo tổng hợp kết quả triển khai `G1-09` |

---

## 4. Tóm tắt ngắn gọn các bước triển khai
1. **Task 1 — Helper Prompt & Context:** Viết failing test -> cài đặt `load_system_prompt` và `format_context` -> chạy `pytest` pass (2/2).
2. **Task 2 — Luồng RAG Streaming:** Viết failing test cho trường hợp biên và stream chunk -> cài đặt `stream_baseline` & `run_baseline` -> chạy `pytest` pass (5/5).
3. **Task 3 — CLI 2 chế độ:** Viết failing test đọc mẫu CSV -> cài đặt `load_sample_questions` và `main` (`argparse`) -> chạy `pytest` pass (6/6).
4. **Task 4 — Kiểm thử thực tế & Báo cáo:** Chạy `ruff check` (All checks passed), chạy thử thực tế `--eval-sample 2` (bổ sung fallback model Gemini khi `gemini-2.5-flash` trả `404`), chạy lại `pytest` (6/6 pass) và xuất báo cáo tổng hợp.
