"""Quản lý kết nối ChromaDB: khởi tạo collection, nạp vector tài liệu (upsert) và truy vấn top-k."""

from pathlib import Path
from typing import Any

import chromadb
from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection

from src.config import get_settings

_DEFAULT_PERSIST_DIR = Path("data/chroma_db")


def get_chroma_client(
    persist_dir: Path | None = None,
    use_http: bool = False,
) -> ClientAPI:
    """Khởi tạo ChromaDB client (PersistentClient local hoặc HttpClient khi chạy Docker)."""
    if use_http:
        settings = get_settings()
        return chromadb.HttpClient(host=settings.chroma_host, port=settings.chroma_port)

    target_dir = persist_dir or _DEFAULT_PERSIST_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(target_dir))


def get_collection(client: ClientAPI, name: str | None = None) -> Collection:
    """Lấy hoặc tạo mới collection lưu trữ vector tài liệu PTIT."""
    collection_name = name or get_settings().chroma_collection
    return client.get_or_create_collection(name=collection_name)


def upsert_chunks(
    chunks: list[str],
    metadatas: list[dict[str, Any]],
    ids: list[str],
    collection: Collection | None = None,
    batch_size: int = 100,
) -> int:
    """Lưu hoặc cập nhật (idempotent) danh sách đoạn văn bản kèm metadata vào ChromaDB."""
    if not chunks:
        return 0
    if not (len(chunks) == len(metadatas) == len(ids)):
        raise ValueError("chunks, metadatas và ids phải có cùng độ dài.")

    target_col = collection or get_collection(get_chroma_client())
    for start in range(0, len(chunks), batch_size):
        end = start + batch_size
        target_col.upsert(
            documents=chunks[start:end],
            metadatas=metadatas[start:end],
            ids=ids[start:end],
        )
    return len(chunks)


def query_collection(
    query: str,
    top_k: int = 5,
    collection: Collection | None = None,
) -> list[dict[str, Any]]:
    """Truy vấn top-k đoạn văn bản liên quan nhất kèm metadata và khoảng cách."""
    target_col = collection or get_collection(get_chroma_client())
    raw = target_col.query(
        query_texts=[query],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    ids = (raw.get("ids") or [[]])[0]
    docs = (raw.get("documents") or [[]])[0]
    metas = (raw.get("metadatas") or [[]])[0]
    dists = (raw.get("distances") or [[]])[0]

    return [
        {
            "id": item_id,
            "text": doc_text,
            "metadata": meta,
            "distance": dist,
        }
        for item_id, doc_text, meta, dist in zip(ids, docs, metas, dists, strict=True)
    ]
