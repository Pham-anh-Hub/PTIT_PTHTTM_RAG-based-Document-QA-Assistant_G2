# Spec Kiểm Tra & Hoàn Thiện 5 Bước Đầu Giai Đoạn 1 (`G1-01` → `G1-05`)

**Ngày lập:** 2026-12-30  
**Tham chiếu kế hoạch:** [Ke_hoach_du_an_PTHTTM.md](../../Ke_hoach_du_an_PTHTTM.md) | [Phan_Cong_Cong_Viec_Nhom2_RAG.xlsx](../../Phan_Cong_Cong_Viec_Nhom2_RAG.xlsx)  
**Mục tiêu:** Lọc lại hiện trạng thực tế trong repo, chuẩn hóa tiêu chí nghiệm thu và định nghĩa chi tiết các phần việc còn thiếu để chốt hoàn thành **100% từ `G1-01` đến `G1-05`** trước khi chuyển sang `G1-06` (Chunking & Nạp ChromaDB).

---

## Tổng Quan Hiện Trạng (Audit ngày 30/12/2026)

| Mã CV | Tên công việc | Trạng thái hiện tại | Khoảng trống cần xử lý |
| :--- | :--- | :--- | :--- |
| **G1-01** | Chốt đề tài, phạm vi & phân công | **Đã xong** | Đã có kế hoạch, spec kiến trúc và bảng phân công 3 thành viên. |
| **G1-02** | Thiết lập Repo, cấu trúc `app/` & môi trường chung | **Đạt ~75%** | Đã có khung `app/` + `.github/workflows/ci.yml`; còn thiếu cài gói vào `.venv`, sửa `globals` + `eslint.config.js` ở Frontend, và `.vscode/settings.json`. |
| **G1-03** | Thu thập kho tài liệu `Document_Files/` | **Đạt ~95%** | Đã có **28 file** (`.pdf`, `.docx`) thuộc 6 nhóm tài liệu; cần kiểm tra chuẩn hóa tên file lỗi encoding (ví dụ `QÄ_ 3160...`). |
| **G1-04** | Kiểm tra định dạng, lọc file scan/trùng/lạc chủ đề | **Chưa xong (0%)** | `app/data/inventory_report.csv` mới có dòng header; `app/notebooks/01_eda_clean.ipynb` mới là khung mẫu. |
| **G1-05** | Pipeline đọc (`loader.py`), làm sạch (`cleaner.py`) & Metadata | **Đạt ~30%** | `cleaner.py` đã có hàm `clean_text()` cơ bản; `loader.py` (`load_pdf`, `load_docx`) mới là `NotImplementedError` và chưa có hàm xóa header/footer lặp. |

---

## Chi Tiết Yêu Cầu & Tiêu Chí Nghiệm Thu Từng Bước

### Bước 1 (`G1-01`): Chốt đề tài, phạm vi & phân công nhóm
- **Hiện trạng:** Đã chốt đề tài *Hệ thống Trợ lý Hỏi Đáp Tài liệu Nội bộ PTIT (RAG-based Document QA Assistant)* đáp ứng CLO1 & CLO2, cùng stack chuẩn (`FastAPI` + `React (Vite)` + `ChromaDB` + `MLflow` + `Docker Compose` + `GitHub Actions`).
- **Hành động kiểm tra:**
  - Xác nhận cả 3 thành viên đều nắm rõ phần việc trong `Phan_Cong_Cong_Viec_Nhom2_RAG.xlsx`.
- **Definition of Done (DoD):** Có đủ tài liệu kế hoạch + phân công đã đồng bộ sang `React (Vite)` trong `docs/`. → **ĐẠT**.

---

### Bước 2 (`G1-02`): Thiết lập Repository, Cấu trúc `app/` & Môi trường Phát triển Chung
- **Hiện trạng đã có:**
  - Toàn bộ khung thư mục `app/` (`backend/`, `frontend/`, `src/`, `notebooks/`, `prompts/`, `data/`, `docker/`, `tests/`) và `.github/workflows/ci.yml`.
  - File `app/requirements.txt`, `app/.env.example`, `app/.gitignore`, `app/README.md`, `app/docker-compose.yml`.
- **Các lỗi/thiếu sót cần xử lý dứt điểm:**
  1. **Môi trường Python (`.venv`):** Cài đầy đủ thư viện vào `.venv` ở root (`..\.venv\Scripts\pip install -r .\requirements.txt` khi đứng ở `app/`).
  2. **Frontend `React (Vite)`:**
     - Sửa `"globals": "^25.11.0"` → `"globals": "^15.11.0"` trong `app/frontend/package.json`.
     - Bổ sung cấu hình ESLint 9 flat config vào `app/frontend/eslint.config.js` (hiện đang rỗng).
     - Chạy `npm install`, `npm run lint`, `npm run build` thành công.
  3. **Cấu hình IDE (`.vscode/settings.json`):** Thêm `"python.analysis.extraPaths": ["./app"]` để Pylance nhận diện đúng `src.*` và `backend.*` khi mở workspace ở thư mục cha.
  4. **Git hygiene:** Đảm bảo `.venv/` nằm trong `.gitignore` ở root (hoặc không bị `git add` nhầm).
- **Lệnh kiểm tra DoD:**
  ```powershell
  # Tại thư mục app/
  ..\.venv\Scripts\python -m pytest -q
  ..\.venv\Scripts\ruff check src backend tests
  cd frontend; npm run lint; npm run build
  ```
  - Kỳ vọng: `pytest` pass 100%, `ruff` exit `0`, `npm run lint` & `npm run build` exit `0`.

---

### Bước 3 (`G1-03`): Thu thập & Chuẩn hóa Kho Tài liệu `Document_Files/`
- **Hiện trạng đã có:** `Document_Files/` hiện có **28 file** phủ đủ 6 nhóm mục tiêu:
  1. *Sổ tay sinh viên:* `So tay sinh vien.pdf`
  2. *Thủ tục hành chính & Mẫu đơn:* `Hướng dẫn thủ tục hành chính.docx` + 12 file trong `MẪU ĐƠN/`
  3. *Đánh giá thực tập & Đồ án:* `3185QD_2025.pdf`, `Quy định đánh giá thực tập tốt nghiệp và đồ án.docx`
  4. *Quy chế NCKH & Văn hóa:* `QD_191_Van_hoa_hoc_duong_d07815650c.pdf`, `QÄ_ 3160...pdf`, `QĐ 521...pdf`, `QĐ 999...pdf`
  5. *Quy định thực tập tốt nghiệp:* `449-Quy đinh về tổ chức thực tập tốt nghiệp...pdf`, `Quy định tổ chức thực tập...docx`
  6. *Đăng ký học tập & Hướng dẫn khác:* `HDSD_QLDTTX.pdf`, `Tài liệu hướng dẫn đăng ký học tập...docx`, `HDSD LMS Sinh Vien.pdf`, `HDSD-DRL-Can su lop.docx`, `HDSD-DRL-SV.docx`, `HDSD-DVMC-SV.docx`
- **Các điểm cần rà soát lại:**
  1. Có file bị lỗi encoding tên file: `QÄ_ 3160 - Quy che QL vÃ  ho tro thuc hien du an DMST cua nguoi há»_c.pdf` → cần đổi tên chuẩn hoặc ghi nhận rõ trong bảng kiểm kê để tránh lỗi path trên Windows/Docker Linux.
  2. Có 2 cặp PDF/DOCX có khả năng **trùng nội dung** (cùng tên về thực tập tốt nghiệp & đánh giá thực tập/đồ án) → chuyển sang Bước 4 (`G1-04`) để đối chiếu nội dung và quyết định giữ bản nào.
- **DoD:** Tất cả file trong `Document_Files/` mở được bình thường, tên file hợp lệ UTF-8/ASCII, không lỗi ký tự đường dẫn.

---

### Bước 4 (`G1-04`): Kiểm tra Định dạng, Lọc File Scan / Trùng lặp & Tính Đồng nhất
- **Mục tiêu:** Tránh đưa rác (trang scan không chữ, văn bản trùng lặp, văn bản hết hiệu lực hoặc lạc chủ đề) vào `ChromaDB`.
- **Thiết kế phần thực thi:**
  1. Hoàn thiện script/hàm audit (gọi trong `app/notebooks/01_eda_clean.ipynb`) quét toàn bộ `../Document_Files/` và ghi kết quả ra `app/data/inventory_report.csv` với các cột:
     - `filename`, `doc_group`, `format` (`pdf`/`docx`), `pages`, `total_chars`, `avg_chars_per_page`, `has_text_layer` (`True`/`False`), `status` (`KEEP` / `DROP_SCAN` / `DROP_DUPLICATE` / `DROP_OFFTOPIC`), `notes`.
  2. **Quy tắc lọc cụ thể:**
     - **Phát hiện PDF scan:** Với file `.pdf`, nếu `avg_chars_per_page < 50` hoặc tổng số trang có text `< 20%` → đánh dấu `DROP_SCAN` (ghi chú rõ file nào bị loại).
     - **Kiểm tra trùng lặp:** So sánh các cặp `.pdf` và `.docx` cùng chủ đề (như cặp thực tập `449-...pdf` vs `Quy định tổ chức thực tập...docx`, cặp `3185QD_2025.pdf` vs `Quy định đánh giá...docx`). Nếu trùng >85% nội dung thì giữ 1 bản sạch nhất (`KEEP`) và đánh dấu bản còn lại `DROP_DUPLICATE`.
     - **Kiểm tra lạc chủ đề / lỗi font:** Kiểm tra các file như `QD_191_Van_hoa_hoc_duong...pdf` hoặc lỗi font TCVN3/VNI (ký tự vỡ dấu) để chốt giữ hoặc loại (`DROP_OFFTOPIC` / `DROP_ENCODING`).
- **DoD:**
  - File `app/data/inventory_report.csv` có đủ **28 dòng** (1 dòng/file), cột `status` được điền đầy đủ và có lý do ở `notes`.
  - Notebook `app/notebooks/01_eda_clean.ipynb` chạy từ trên xuống dưới không lỗi, in ra bảng thống kê: tổng số file, số file `KEEP`, số file `DROP_*`, tổng số trang/ký tự sạch.

---

### Bước 5 (`G1-05`): Xây dựng Pipeline Đọc, Làm sạch Văn bản & Trích xuất Metadata
- **Mục tiêu:** Đóng gói thành module Python dùng chung tại `app/src/ingestion/` để cả `01_eda_clean.ipynb` và `FastAPI /upload` đều gọi được.
- **Thiết kế kỹ thuật chi tiết:**
  1. **`app/src/ingestion/loader.py`:**
     - `load_pdf(path: Path, doc_group: str = "general") -> list[RawDocument]`:
       - Dùng `pymupdf` (`fitz.open(path)`) đọc từng trang (1-indexed `page`).
       - Bỏ qua các trang có độ dài text sau strip `< 30` ký tự (tránh chunk rỗng từ trang bìa/ảnh scan).
       - Gắn metadata: `{"source": path.name, "page": page_idx, "doc_group": doc_group, "doc_type": "pdf"}`.
     - `load_docx(path: Path, doc_group: str = "general") -> list[RawDocument]`:
       - Dùng `python-docx` trích xuất **cả `doc.paragraphs` và `doc.tables`** (chuyển mỗi hàng bảng thành dòng phân cách ` | ` để không mất dữ liệu trong 12 mẫu đơn và bảng quy định).
       - Gắn metadata: `{"source": path.name, "page": 1, "doc_group": doc_group, "doc_type": "docx"}`.
     - `load_directory(root: Path, inventory_csv: Path | None = None) -> tuple[list[RawDocument], list[str]]`:
       - Nếu có `inventory_report.csv`, chỉ nạp các file có `status == "KEEP"`; trả về `(danh_sach_RawDocument, danh_sach_file_bo_qua)`.
  2. **`app/src/ingestion/cleaner.py`:**
     - Giữ `clean_text(text: str) -> str`: chuẩn hóa `NFC`, xóa ký tự điều khiển (`\x00-\x08`, `\x0b`, `\x0c`, `\x0e-\x1f`), gộp khoảng trắng/dòng trống thừa.
     - Bổ sung `remove_repeated_headers_footers(pages: list[RawDocument], min_repeat_ratio: float = 0.5) -> list[RawDocument]`: phát hiện dòng đầu/cuối trang lặp lại ở >= 50% số trang của cùng một file PDF (ví dụ tên văn bản, số trang `"Trang 1/20"`) và loại bỏ trước khi chunking.
  3. **Kiểm thử đơn vị (`app/tests/test_ingestion.py`):**
     - Test `load_docx` đọc được cả text trong bảng (`table`).
     - Test `load_pdf` bỏ qua trang trắng/scan và giữ đúng số `page` + `source`.
     - Test `clean_text` chuẩn hóa NFC + `remove_repeated_headers_footers` xóa đúng header lặp.
- **DoD:**
  - Chạy `pytest tests/test_ingestion.py -v` **pass 100%**.
  - Chạy thử `load_directory` trên tập file `KEEP` trong `Document_Files/` trích xuất sạch tiếng Việt có dấu, đọc được nội dung bảng biểu của 12 mẫu đơn và không còn header/footer lặp.

---

## Checklist Tổng Hợp Nghiệm Thu (5 Bước Đầu Giai Đoạn 1)

- [x] **G1-01:** Chốt đề tài, phạm vi CLO1/CLO2 & bảng phân công 3 thành viên.
- [ ] **G1-02:** Cài `.venv` (`requirements.txt`), sửa `frontend/package.json` (`globals`) + `eslint.config.js`, pass `pytest` + `ruff` + `npm run build`.
- [ ] **G1-03:** Chuẩn hóa tên file lỗi encoding trong `Document_Files/` (đặc biệt file `QÄ_ 3160...pdf`).
- [ ] **G1-04:** Hoàn thiện `01_eda_clean.ipynb` và xuất đủ 28 dòng trong `app/data/inventory_report.csv` (chốt danh sách `KEEP` vs `DROP_*`).
- [ ] **G1-05:** Hoàn thiện `loader.py` (`load_pdf`, `load_docx`, `load_directory`), `cleaner.py` (xóa header/footer lặp) và pass `tests/test_ingestion.py`.
