# PTIT RAG-based Document QA Assistant (`app/`)

Thư mục này chứa toàn bộ mã nguồn, cấu hình Docker, kiểm thử và notebook thực nghiệm của **Nhóm 2** (học phần *Phát triển các Hệ thống Thông minh*).

## Cấu trúc thư mục
- `backend/`: Máy chủ API **FastAPI** (port `8000`) xử lý `/health`, `/chat`, `/upload`, `/documents`.
- `frontend/`: Giao diện Web **React (Vite + Tailwind CSS)** (port `3000` qua Nginx).
- `src/`: Lõi xử lý Python dùng chung cho cả Notebook thực nghiệm (CLO1) và Backend (CLO2).
- `notebooks/`: Jupyter Notebooks cho EDA (`01_eda_clean.ipynb`) và thực nghiệm so sánh mô hình (`02_clo1_eval.ipynb`).
- `prompts/`: Các phiên bản System Prompt YAML (fallback khi MLflow chưa có prompt).
- `data/`: Bộ câu hỏi kiểm thử chuẩn (`golden_dataset.csv`), báo cáo file sạch (`inventory_report.csv`) và lưu trữ ChromaDB.
- `docker/`: `Dockerfile.backend`, `Dockerfile.frontend`, `nginx.conf`.
- `tests/`: Unit test với `pytest` cho pipeline dữ liệu và FastAPI.

## Chạy nhanh bằng Docker Compose
```bash
cd app
cp .env.example .env
# Điền GEMINI_API_KEY, GROQ_API_KEY vào file .env
docker compose up --build
```
- Frontend (React): `http://localhost:3000`
- Backend Swagger Docs: `http://localhost:8000/docs`
- MLflow Tracking UI: `http://localhost:5000`
- ChromaDB API: `http://localhost:8001`
