# Thiết kế Hệ thống Trợ lý Hỏi Đáp Tài liệu Nội bộ PTIT (RAG-based Document QA Assistant)

**Ngày:** 2026-12-28  
**Phạm vi:** Đồ án học phần *Phát triển các hệ thống thông minh* (CLO1 & CLO2)  
**Ràng buộc cốt lõi:** 3 thành viên | Thời gian 8 ngày | Ưu tiên API miễn phí (không GPU rời trả phí)  
**Phương án đã chọn:** Phương án A — *API-First + Cloud-Lite LLMOps* (Demo thực tế qua `docker compose up` với giao diện React UI)

---

## 1. Mục tiêu & Bối cảnh (Intent & Why)

Nhóm xây dựng hệ thống Chatbot hỏi đáp thông minh dựa trên kho tài liệu nội bộ tiếng Việt của sinh viên PTIT hiện có trong thư mục `Document_Files/` (gồm hơn 25 file `.pdf` và `.docx` như *Sổ tay sinh viên 2025*, *Quy chế NCKH*, *Quy định thực tập/đồ án tốt nghiệp*, *Hướng dẫn thủ tục hành chính* và 12 *Mẫu đơn*).

Hệ thống cần đáp ứng đồng thời hai chuẩn đầu ra của môn học:
- **CLO1 (Đánh giá mô hình):** Thử nghiệm, so sánh định lượng tối thiểu 3–4 thuật toán/mô hình (Embedding, Sparse/Dense Retrieval và LLM) trên cùng một bộ dữ liệu kiểm thử chuẩn (Golden Dataset) bằng các độ đo khách quan (Ragas + Latency) trước khi chọn cấu hình tối ưu.
- **CLO2 (Triển khai hệ thống LLMOps):** Thiết kế và đóng gói kiến trúc hoàn chỉnh gồm Vector Database, Backend API, Web UI, Experiment Tracking & Prompt Registry, Monitoring, Containerization (Docker) và CI/CD Pipeline (GitHub Actions).

### Làm rõ quan trọng: "Học dữ liệu bằng `.py` / `.ipynb`" trong bài toán RAG vs. Training/Fine-tuning
Trong đồ án này, nhóm **không** thực hiện train lại (hay fine-tune) trọng số của mô hình ngôn ngữ lớn (LLM) trên 25 file tài liệu vì 3 lý do: (1) không có GPU mạnh và chỉ có 8 ngày, (2) fine-tune trên lượng văn bản ít dễ gây ảo giác (hallucination) và sai lệch số liệu quy chế, (3) mỗi khi trường ban hành quy định mới sẽ phải train lại rất tốn kém.

Thay vào đó, các thuật toán Học máy / Xử lý ngôn ngữ tự nhiên (NLP) và file `.ipynb`, `.py` đóng vai trò sau:
1. **File `.ipynb` (Jupyter Notebook — Khám phá & Thực nghiệm CLO1):**
   - Khám phá dữ liệu (EDA), kiểm tra chất lượng trích xuất văn bản từ `.pdf`/`.docx`, lọc nhiễu, thử nghiệm chiến lược cắt đoạn (chunking).
   - Thực nghiệm các mô hình biểu diễn văn bản & truy xuất: đối chiếu thuật toán truyền thống **BM25 / TF-IDF** (Sparse Retrieval) với các mô hình **Dense Embedding** (`BGE-M3`, `PhoBERT / Vietnamese-Bi-Encoder`, `Google text-embedding-004`).
   - Thực nghiệm kết hợp với các LLM (`Gemini`, `Llama 3`, `Mistral/Mixtral`), chấm điểm tự động bằng **Ragas** và ghi log kết quả lên **MLflow**.
2. **File `.py` (Production Pipeline — Triển khai CLO2):**
   - Đóng gói pipeline làm sạch, chunking, embedding và lưu vào **ChromaDB** (gọi là *Ingestion Pipeline*).
   - Đóng gói **FastAPI** (xử lý truy xuất + gọi LLM kèm trích dẫn nguồn), **React (Vite)** (giao diện web chatbot), script đánh giá tự động và unit test.

---

## 2. Mục tiêu, Phi mục tiêu & Điểm cần tránh

### Mục tiêu (Goals)
- Trả lời chính xác các câu hỏi tiếng Việt về quy chế, thủ tục sinh viên PTIT, luôn kèm **trích dẫn tên tài liệu và số trang/mục**.
- Hoàn thành ma trận thực nghiệm CLO1 với tối thiểu 3 mô hình Embedding/Retrieval và 3 LLM miễn phí, có biểu đồ so sánh trên MLflow.
- Hoàn chỉnh kiến trúc LLMOps (FastAPI + React + ChromaDB + MLflow + Docker Compose + GitHub Actions) trong **8 ngày** với **3 thành viên**.
- Bàn giao đầy đủ: Báo cáo sơ lược dự án, Kế hoạch triển khai chi tiết, mã nguồn + Docker, hệ thống đánh giá tự động và Báo cáo kiến trúc LLMOps.

### Phi mục tiêu (Non-Goals)
- Không fine-tune hay pre-train mô hình LLM từ đầu.
- Không sử dụng dịch vụ trả phí (OpenAI API trả phí, thuê server GPU cloud).
- Không xây dựng hệ thống phân quyền người dùng phức tạp (login/RBAC) hay tích hợp đa kênh (Zalo/Messenger).
- Không tự huấn luyện mô hình OCR; nếu phát hiện file PDF dạng ảnh scan trong bước EDA, chỉ dùng giải pháp trích xuất sẵn có hoặc loại khỏi tập core nếu không đọc được.

### Điểm cần tránh (Anti-Goals)
- Trả lời bịa đặt (hallucination) không có căn cứ trong `Document_Files/`.
- Cố chạy LLM local nặng qua Ollama trên laptop không GPU làm treo máy và trễ hạn 8 ngày.
- Bỏ qua bước lọc/clean dữ liệu khiến chunk bị vỡ bảng biểu hoặc dính header/footer lặp lại.

---

## 3. Các phương án đã cân nhắc & Lý do lựa chọn

| Tiêu chí | Phương án A: API-First + Cloud-Lite (Đã chọn) | Phương án B: Hybrid Local Ollama | Phương án C: MVP Tối giản |
| :--- | :--- | :--- | :--- |
| **Cách chạy LLM** | Gemini API + Groq API (miễn phí, tốc độ cao) | Ollama local (Llama 3, Mistral) | Gemini API (ít mô hình hơn) |
| **Phần cứng yêu cầu** | Laptop thường, không cần GPU rời | Cần GPU >= 8GB VRAM để chạy kịp | Laptop thường |
| **Tốc độ Eval (Ragas)** | Vài phút cho mỗi cấu hình (cần delay tránh rate-limit) | Nhiều giờ nếu chạy CPU | Nhanh |
| **Độ phủ CLO1 & CLO2** | Đạt 100% (đủ 3+ Embedding, 3+ LLM, FastAPI, Docker, CI/CD, MLflow) | Đạt 100% nhưng rủi ro trễ tiến độ cao | Mỏng ở phần tách tầng API & Registry (CLO2) |

**Kết luận:** Chọn **Phương án A** vì tận dụng được API miễn phí tốc độ cao của Google AI Studio (Gemini) và Groq (Llama 3, Mistral/Mixtral), giúp 3 thành viên chạy song song và hoàn thành trọn vẹn cả CLO1 lẫn CLO2 trong 8 ngày.

---

## 4. Kiến trúc hệ thống & Luồng xử lý chi tiết

### 4.1. Luồng Lọc, Clean dữ liệu & Embedding (`notebooks/01_eda_clean.ipynb` -> `src/ingestion/`)
1. **Kiểm kê & Phân loại (`Data Audit`):**
   - Quét toàn bộ `Document_Files/`. Phân tách nhóm file `.pdf` (đặc biệt lưu ý `Sổ Tay Sinh Viên ... 2025.pdf` ~15MB và các file `QĐ_*.pdf`) và nhóm `.docx` (bao gồm các văn bản hướng dẫn và 12 file mẫu đơn trong `MẪU ĐƠN/`).
   - Kiểm tra xem file PDF nào là *text-based* (trích xuất được chữ trực tiếp) và file nào là *scanned/image-based* (số ký tự trích xuất gần bằng 0) để có phương án xử lý hoặc lọc bỏ rõ ràng trong báo cáo.
2. **Trích xuất & Làm sạch (`Extract & Clean`):**
   - Dùng `pymupdf` (`fitz`) hoặc `pdfplumber` cho `.pdf` (giữ được cấu trúc trang và bảng); dùng `python-docx` cho `.docx` (đọc cả `paragraphs` và `tables` vì các mẫu đơn/quy định có nhiều bảng).
   - Chuẩn hóa tiếng Việt về Unicode dựng sẵn (**NFC**) để tránh lỗi tìm kiếm/embedding khi so khớp dấu tiếng Việt.
   - Loại bỏ nhiễu: ký tự điều khiển, khoảng trắng thừa, dòng trống liên tiếp, và các header/footer lặp lại ở đầu/cuối mỗi trang PDF.
   - Gắn **Metadata** chuẩn cho từng đoạn văn bản: `source` (tên file), `category` (thư mục chủ đề), `page` (số trang hoặc vị trí), `doc_type` (`pdf`/`docx`).
3. **Chunking & Lưu Vector DB:**
   - Dùng `RecursiveCharacterTextSplitter` với bộ dấu ngắt ưu tiên tiếng Việt/cấu trúc văn bản (`\n\n`, `\n`, `. `, ` `) với cấu hình thử nghiệm `chunk_size` khoảng 800–1000 ký tự, `chunk_overlap` 150–200 ký tự.
   - Sinh vector bằng mô hình Embedding và lưu vào **ChromaDB** (chạy dưới dạng container riêng hoặc persist volume để Backend kết nối qua HTTP).

### 4.2. Thực nghiệm & Đánh giá CLO1 (`notebooks/02_clo1_eval.ipynb` -> `src/eval/`)
- **Bộ dữ liệu chuẩn (Golden Dataset):** Xây dựng file `data/golden_dataset.json` gồm **30–40 cặp** `(question, ground_truth, reference_doc)` phủ đều các thư mục trong `Document_Files/` (thủ tục hành chính, NCKH, thực tập, đồ án, đăng ký học tập, sổ tay sinh viên).
- **Các mô hình/thuật toán đưa vào so sánh (Đánh giá 2 giai đoạn để tối ưu quota Free API trong 2 ngày):**
  - *Giai đoạn 1 — So sánh 4 phương pháp Retrieval / Embedding (chấm Context Precision, Context Recall & Latency):*
    1. **BM25** (Baseline truy xuất từ khóa theo học máy thống kê).
    2. **PhoBERT / Vietnamese-Bi-Encoder** (`bkai-foundation-models/vietnamese-bi-encoder` — mô hình tối ưu tiếng Việt).
    3. **BGE-M3** (`BAAI/bge-m3` — đa ngôn ngữ, mạnh về văn bản dài; chạy thử nghiệm trên Google Colab miễn phí nếu máy local ít RAM).
    4. **Google Embedding** (`text-embedding-004` / `gemini-embedding-001` qua Gemini API miễn phí).
  - *Giai đoạn 2 — Chọn Top 1–2 bộ Retrieval tốt nhất ghép với 3 LLM Generator (chấm đủ 4 chỉ số Ragas + Latency):*
    1. **Gemini 2.5 Flash** (Google AI Studio Free Tier).
    2. **Llama 3.3 70B / Llama 3.1 8B** (Groq Free Tier).
    3. **Mistral / Mixtral** (Groq hoặc HuggingFace/OpenRouter Free Tier).
  - *Lưu ý triển khai Production (Quyết định kỹ thuật):* Để Docker image gọn nhẹ và GitHub Actions build nhanh, tầng Production `backend` sẽ ưu tiên dùng **API Embedding** (`text-embedding-004`) hoặc mô hình nhẹ (`vietnamese-bi-encoder`), tránh nhồi PyTorch + weight `BGE-M3` (~2.2GB) vào image nếu không cần thiết.
- **Độ đo & Tracking:**
  - Dùng **Ragas** chấm 4 chỉ số: *Faithfulness*, *Answer Relevancy*, *Context Precision*, *Context Recall* kết hợp đo *Average Latency (s)*. (Lưu ý cấu hình `sleep`/batch nhỏ khi gọi LLM giám khảo để không vượt quá rate limit của free tier).
  - Toàn bộ tham số (embedding, llm, chunk_size, top_k, prompt_version) và điểm số được log lên **MLflow** để xuất bảng/biểu đồ so sánh cho báo cáo.

### 4.3. Kiến trúc Sản phẩm & LLMOps (CLO2)
- **Backend (`FastAPI`):** Cung cấp REST API (`/health`, `/chat`, `/ingest`, `/metrics`). Thực hiện truy xuất top-k từ ChromaDB theo cơ chế **hỏi-đáp đơn lượt (stateless single-turn)** để giữ độ trễ thấp và tiết kiệm token free-tier; ghép Prompt từ template quản lý phiên bản, gọi LLM tốt nhất từ kết quả CLO1, trả về câu trả lời kèm danh sách trích dẫn (`source`, `page`, `snippet`) và thời gian phản hồi.
- **Frontend (`React` + `Vite` + `Tailwind CSS`):** Giao diện Web Chatbot thực tế để demo với giảng viên (`http://localhost:3000`, đóng gói bằng Nginx trong Docker và dễ deploy lên Vercel/Netlify sau này): hiển thị lịch sử chat trong phiên, nguồn trích dẫn (collapsible/drawer), cho phép upload thêm tài liệu `.pdf`/`.docx` mới vào hệ thống, và hiển thị thông số model/latency đang chạy.
- **LLMOps Registry & Monitoring (`MLflow` + Log):**
  - MLflow dùng để tracking toàn bộ thực nghiệm CLO1 và lưu Prompt Registry (`v1`, `v2`...); tầng Backend đọc prompt có sẵn file YAML local làm fallback để `docker compose up` luôn khởi động thành công ngay cả khi MLflow chưa được seed.
  - Ghi log truy vấn thực tế (query, retrieved chunks, latency, status) ra file JSONL/SQLite và log metric lên MLflow.
- **Containerization & CI/CD (Demo Local Docker Compose):**
  - `Dockerfile` cho Backend và Frontend; `docker-compose.yml` kết nối 4 service: `backend`, `frontend`, `chromadb`, `mlflow` với persistent volumes để chạy demo ổn định trên laptop (không bị giới hạn RAM 512MB như cloud free-tier).
  - **GitHub Actions (`.github/workflows/ci.yml`):** Tự động chạy `ruff` (lint), `pytest` (unit test cho module clean/chunking & API health), và kiểm tra `docker compose build` mỗi khi push code hoặc mở Pull Request.

---

## 5. Phân công & Lộ trình 8 ngày cho 3 thành viên

- **Thành viên 1 (Data & RAG Core Engineer):** Lọc, clean dữ liệu `Document_Files/`, viết notebook EDA, xây dựng Ingestion pipeline vào ChromaDB, chủ trì tạo 30–40 câu Golden Dataset.
- **Thành viên 2 (ML/Evaluation & MLflow Engineer):** Xây dựng notebook và script thực nghiệm CLO1 (BM25 + 3 Embeddings + 3 LLMs), chạy Ragas evaluation, tích hợp MLflow Tracking & Prompt Registry, tổng hợp biểu đồ kết quả.
- **Thành viên 3 (Backend, UI & DevOps Engineer):** Xây dựng FastAPI + React UI, thiết lập `Dockerfile` + `docker-compose.yml`, cấu hình GitHub Actions CI/CD, viết unit test và tổng hợp sơ đồ kiến trúc LLMOps.

| Giai đoạn | Mục tiêu chính | Đầu ra cụ thể |
| :--- | :--- | :--- |
| **Ngày 1–2** | Chốt đề tài, Audit dữ liệu & Baseline | Báo cáo sơ lược dự án; `01_eda_clean.ipynb`; Ingestion chạy được vào ChromaDB; 30–40 câu Golden Dataset. |
| **Ngày 3–4** | Thực nghiệm CLO1 & Backend API | Chạy xong ma trận so sánh Embedding + LLM với Ragas & MLflow; FastAPI `/chat` và `/ingest` hoạt động. |
| **Ngày 5–6** | Hoàn thiện Web UI & Đóng gói Docker | Giao diện React hoàn chỉnh (có trích dẫn & upload); `docker-compose.yml` chạy đồng bộ 4 service; GitHub Actions CI xanh. |
| **Ngày 7–8** | Kiểm thử toàn trình & Hoàn thiện Báo cáo | Chạy automated RAG eval trên cấu hình chốt; xuất biểu đồ MLflow; hoàn thiện Báo cáo kiến trúc LLMOps & Slide bảo vệ. |

---

## 6. Phần để ngỏ cho bước lập kế hoạch thực thi (Builder Scope)
- Phiên bản thư viện chi tiết trong `requirements.txt` (tương thích Python 3.10/3.11 và Ragas/LangChain mới nhất).
- Thời gian nghỉ (`time.sleep`) cụ thể giữa các request để tránh chạm giới hạn RPM/TPM của Gemini/Groq free tier khi chạy Ragas.
- Cấu trúc chi tiết các file test trong `tests/` và giao diện cụ thể trên React.
