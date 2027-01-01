"""Chia nhỏ văn bản thành các đoạn (chunks) có độ chồng lấn hợp lý và giữ nguyên metadata nguồn."""

from dataclasses import dataclass
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.ingestion.cleaner import clean_text
from src.ingestion.loader import RawDocument


@dataclass
class DocumentChunk:
    """Một đoạn văn bản đã làm sạch kèm ID cố định và metadata để nạp vào ChromaDB."""

    id: str
    text: str
    metadata: dict[str, Any]


def split_text(text: str, chunk_size: int = 900, chunk_overlap: int = 150) -> list[str]:
    """Cắt văn bản ưu tiên theo đoạn và dấu câu tiếng Việt."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_text(text)


def _sanitize_metadata(metadata: dict[str, Any]) -> dict[str, str | int | float | bool]:
    """Chuyển metadata về các kiểu cơ bản mà ChromaDB hỗ trợ."""
    sanitized: dict[str, str | int | float | bool] = {}
    for key, val in metadata.items():
        if isinstance(val, (str, int, float, bool)):
            sanitized[key] = val
        elif val is not None:
            sanitized[key] = str(val)
    return sanitized


def chunk_documents(
    docs: list[RawDocument],
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> list[DocumentChunk]:
    """Làm sạch, cắt đoạn danh sách RawDocument và gán ID xác định {source}::p{page}::c{idx}."""
    chunks: list[DocumentChunk] = []
    for doc in docs:
        cleaned = clean_text(doc.text)
        if not cleaned:
            continue

        source = str(doc.metadata.get("source", "unknown"))
        page = doc.metadata.get("page", 1)
        base_meta = _sanitize_metadata(doc.metadata)

        parts = split_text(cleaned, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for idx, part in enumerate(parts):
            text_piece = part.strip()
            if not text_piece:
                continue
            chunk_id = f"{source}::p{page}::c{idx}"
            chunk_meta = {**base_meta, "chunk_index": idx}
            chunks.append(DocumentChunk(id=chunk_id, text=text_piece, metadata=chunk_meta))

    return chunks
