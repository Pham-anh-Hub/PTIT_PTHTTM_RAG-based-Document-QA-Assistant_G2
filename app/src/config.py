"""Quản lý cấu hình tập trung (đọc từ biến môi trường / file .env) cho toàn bộ hệ thống."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Lưu trữ tham số kết nối API, ChromaDB, MLflow và cấu hình chunking/retrieval."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    gemini_api_key: str = ""
    groq_api_key: str = ""
    hf_token: str = ""

    chroma_host: str = "localhost"
    chroma_port: int = 8001
    chroma_collection: str = "ptit_docs"
    mlflow_tracking_uri: str = "http://localhost:5000"

    chunk_size: int = 900
    chunk_overlap: int = 150
    top_k: int = 5


@lru_cache
def get_settings() -> Settings:
    """Trả về đối tượng Settings được cache dùng chung trong ứng dụng."""
    return Settings()
