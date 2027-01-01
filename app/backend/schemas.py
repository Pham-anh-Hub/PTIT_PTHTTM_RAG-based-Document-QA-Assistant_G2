"""Định nghĩa các Pydantic schemas (Request/Response) cho REST API của hệ thống RAG."""

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Phản hồi kiểm tra trạng thái sống của Backend và các dịch vụ phụ thuộc."""

    status: str = Field(..., description="Trạng thái tổng thể (ok / degraded)")
    chroma_connected: bool = Field(False, description="Kết nối tới ChromaDB thành công hay chưa")
    mlflow_connected: bool = Field(False, description="Kết nối tới MLflow server thành công hay chưa")


class ChatRequest(BaseModel):
    """Dữ liệu đầu vào khi người dùng gửi câu hỏi từ Frontend React."""

    question: str = Field(..., min_length=1, description="Câu hỏi tiếng Việt của sinh viên PTIT")
    top_k: int = Field(5, ge=1, le=20, description="Số đoạn văn bản liên quan cần truy xuất")


class Citation(BaseModel):
    """Thông tin trích dẫn nguồn tài liệu đính kèm câu trả lời."""

    source: str = Field(..., description="Tên file tài liệu nguồn")
    page: int | str = Field(..., description="Số trang hoặc vị trí đoạn văn")
    snippet: str = Field(..., description="Đoạn trích dẫn ngắn từ tài liệu gốc")
    score: float | None = Field(None, description="Độ tương đồng khi truy xuất")


class ChatResponse(BaseModel):
    """Dữ liệu trả về cho Frontend: câu trả lời, danh sách trích dẫn và độ trễ."""

    answer: str
    citations: list[Citation] = Field(default_factory=list)
    latency_ms: float = 0.0
    model_used: str = ""


class UploadResponse(BaseModel):
    """Phản hồi sau khi nạp thêm tài liệu .pdf hoặc .docx mới vào ChromaDB."""

    filename: str
    chunks_added: int
    message: str


class DocumentInfo(BaseModel):
    """Thông tin tóm tắt của một tài liệu đang lưu trong kho vector."""

    filename: str
    doc_group: str = "general"
    chunk_count: int = 0
