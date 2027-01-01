"""Máy chủ API FastAPI (CLO2) điều phối luồng RAG: nhận câu hỏi, truy xuất ChromaDB, gọi LLM và nạp tài liệu mới."""

import time
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from backend.schemas import (
    ChatRequest,
    ChatResponse,
    DocumentInfo,
    HealthResponse,
    UploadResponse,
)

app = FastAPI(
    title="PTIT RAG Document QA API",
    description="API trợ lý hỏi đáp tài liệu nội bộ PTIT kèm trích dẫn nguồn.",
    version="0.1.0",
)

# Bật CORS để Frontend React (localhost:3000 hoặc domain deploy) gọi API trực tiếp.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    """Kiểm tra trạng thái máy chủ API, kết nối ChromaDB và MLflow."""
    # TODO (TV3 - G2-03): Kiểm tra kết nối thực tế tới ChromaDB và MLflow.
    return HealthResponse(status="ok", chroma_connected=False, mlflow_connected=False)


@app.post("/chat", response_model=ChatResponse, tags=["RAG"])
def chat(request: ChatRequest) -> ChatResponse:
    """Nhận câu hỏi từ người dùng, truy xuất ngữ cảnh từ ChromaDB và sinh câu trả lời kèm trích dẫn."""
    start = time.perf_counter()
    # TODO (TV3 - G2-04): Tích hợp Retriever + LLM tối ưu từ CLO1, PromptRegistry và Monitoring.
    elapsed_ms = (time.perf_counter() - start) * 1000
    return ChatResponse(
        answer="Hệ thống đang ở khung khởi tạo. Vui lòng tích hợp pipeline RAG ở bước tiếp theo.",
        citations=[],
        latency_ms=round(elapsed_ms, 2),
        model_used="unconfigured",
    )


@app.post("/upload", response_model=UploadResponse, tags=["Documents"])
async def upload_document(file: Annotated[UploadFile, File(...)]) -> UploadResponse:
    """Nhận file .pdf hoặc .docx mới, trích xuất/làm sạch, chunking và nạp vào ChromaDB."""
    filename = file.filename or ""
    if not filename.lower().endswith((".pdf", ".docx")):
        raise HTTPException(status_code=400, detail="Chỉ hỗ trợ định dạng .pdf và .docx")

    # TODO (TV3 - G2-04): Gọi src.ingestion (loader -> cleaner -> chunker -> vector_store).
    return UploadResponse(
        filename=filename,
        chunks_added=0,
        message="Khung endpoint /upload đã sẵn sàng để tích hợp pipeline ingestion.",
    )


@app.get("/documents", response_model=list[DocumentInfo], tags=["Documents"])
def list_documents() -> list[DocumentInfo]:
    """Liệt kê danh sách tài liệu đang có trong ChromaDB."""
    # TODO (TV3 - G2-04): Truy vấn metadata danh sách file từ ChromaDB.
    return []
