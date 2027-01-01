"""Cài đặt 4 bộ tìm kiếm (BM25, Vietnamese-Bi-Encoder, BGE-M3, Google Embedding) theo giao diện thống nhất."""

from typing import Any


def retrieve_documents(query: str, method: str = "google_embedding", top_k: int = 5) -> list[dict[str, Any]]:
    """Truy xuất top-k đoạn văn bản liên quan nhất theo phương pháp tìm kiếm được chọn."""
    # TODO (TV2 - G2-01): Cài đặt BM25, Vietnamese-Bi-Encoder, BGE-M3 và Google Embedding.
    raise NotImplementedError(f"Chưa cài đặt bộ tìm kiếm: {method}")
