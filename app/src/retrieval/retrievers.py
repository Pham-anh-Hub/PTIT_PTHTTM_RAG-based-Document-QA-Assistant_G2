"""Cài đặt 4 bộ tìm kiếm (BM25, Vietnamese-Bi-Encoder, BGE-M3, Google Embedding) theo giao diện thống nhất."""

import hashlib
import re
from pathlib import Path
from typing import Any

import numpy as np
from google import genai
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from src.config import get_settings
from src.ingestion.vector_store import get_chroma_client, get_collection

SUPPORTED_METHODS = ("bm25", "vietnamese_bi_encoder", "bge_m3", "google_embedding")

_ST_MODEL_NAMES = {
    "vietnamese_bi_encoder": "bkai-foundation-models/vietnamese-bi-encoder",
    "bge_m3": "BAAI/bge-m3",
}
_GOOGLE_EMBED_MODELS = ("gemini-embedding-001", "text-embedding-004")
_CACHE_DIR = Path("data/cache")

_ST_MODELS: dict[str, SentenceTransformer] = {}
_MEM_EMBED_CACHE: dict[str, tuple[str, np.ndarray]] = {}
_BM25_CACHE: dict[str, tuple[BM25Okapi, list[str], list[str], list[dict[str, Any]]]] = {}


def _tokenize_vi(text: str) -> list[str]:
    """Tách từ đơn giản cho tiếng Việt (lowercase + alphanumeric/Unicode)."""
    return re.findall(r"\w+", text.lower())


def _corpus_fingerprint(ids: list[str]) -> str:
    """Tạo chữ ký ngắn của tập chunks để phát hiện khi dữ liệu ChromaDB thay đổi."""
    joined = f"{len(ids)}:" + "|".join(ids[:5] + ids[-5:])
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]


def load_corpus_chunks() -> tuple[list[str], list[str], list[dict[str, Any]]]:
    """Đọc toàn bộ chunks (ids, documents, metadatas) từ ChromaDB để 4 retriever dùng chung."""
    collection = get_collection(get_chroma_client())
    raw = collection.get(include=["documents", "metadatas"])
    ids = list(raw.get("ids") or [])
    docs = [str(d or "") for d in (raw.get("documents") or [])]
    metas = [dict(m or {}) for m in (raw.get("metadatas") or [])]
    return ids, docs, metas


def _get_st_model(method: str) -> SentenceTransformer:
    """Nạp và giữ cache mô hình SentenceTransformer trong bộ nhớ."""
    if method not in _ST_MODELS:
        _ST_MODELS[method] = SentenceTransformer(_ST_MODEL_NAMES[method])
    return _ST_MODELS[method]


def _load_or_build_embeddings(
    method: str,
    ids: list[str],
    docs: list[str],
) -> np.ndarray:
    """Đọc vector từ cache bộ nhớ/đĩa (.npz) hoặc tính mới nếu chưa có / corpus thay đổi."""
    fp = _corpus_fingerprint(ids)
    if method in _MEM_EMBED_CACHE and _MEM_EMBED_CACHE[method][0] == fp:
        return _MEM_EMBED_CACHE[method][1]

    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = _CACHE_DIR / f"emb_{method}.npz"
    if cache_path.exists():
        try:
            loaded = np.load(cache_path, allow_pickle=False)
            if str(loaded["fingerprint"]) == fp and len(loaded["embeddings"]) == len(docs):
                emb = np.asarray(loaded["embeddings"], dtype=np.float32)
                _MEM_EMBED_CACHE[method] = (fp, emb)
                return emb
        except (OSError, KeyError, ValueError):
            pass

    if method in _ST_MODEL_NAMES:
        model = _get_st_model(method)
        emb = np.asarray(model.encode(docs, show_progress_bar=False), dtype=np.float32)
    else:
        emb = _embed_google_texts(docs)

    np.savez_compressed(cache_path, fingerprint=fp, embeddings=emb)
    _MEM_EMBED_CACHE[method] = (fp, emb)
    return emb


def _embed_google_texts(texts: list[str], batch_size: int = 50) -> np.ndarray:
    """Gọi Google Embedding API theo batch (fallback giữa các model khả dụng)."""
    settings = get_settings()
    if not settings.gemini_api_key:
        raise ValueError("Thiếu GEMINI_API_KEY trong file .env để chạy Google Embedding.")

    client = genai.Client(api_key=settings.gemini_api_key)
    all_vectors: list[list[float]] = []

    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        last_err: Exception | None = None
        for model_name in _GOOGLE_EMBED_MODELS:
            try:
                resp = client.models.embed_content(model=model_name, contents=batch)
                batch_vecs = [list(item.values) for item in (resp.embeddings or [])]
                if len(batch_vecs) == len(batch):
                    all_vectors.extend(batch_vecs)
                    last_err = None
                    break
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                continue
        if last_err is not None:
            raise RuntimeError(f"Lỗi khi gọi Google Embedding: {last_err}") from last_err

    return np.asarray(all_vectors, dtype=np.float32)


def _cosine_top_k(
    query_vec: np.ndarray,
    corpus_vecs: np.ndarray,
    ids: list[str],
    docs: list[str],
    metas: list[dict[str, Any]],
    top_k: int,
) -> list[dict[str, Any]]:
    """Tính cosine similarity giữa query và toàn bộ corpus rồi lấy top-k."""
    q = np.asarray(query_vec, dtype=np.float32).reshape(-1)
    q_norm = np.linalg.norm(q) or 1.0
    c_norms = np.linalg.norm(corpus_vecs, axis=1)
    c_norms = np.where(c_norms == 0.0, 1.0, c_norms)
    scores = (corpus_vecs @ q) / (c_norms * q_norm)

    k = min(top_k, len(ids))
    top_indices = np.argsort(scores)[::-1][:k]
    return [
        {
            "id": ids[idx],
            "text": docs[idx],
            "metadata": metas[idx],
            "score": float(scores[idx]),
        }
        for idx in top_indices
    ]


def _retrieve_bm25(
    query: str,
    ids: list[str],
    docs: list[str],
    metas: list[dict[str, Any]],
    top_k: int,
) -> list[dict[str, Any]]:
    """Truy xuất top-k bằng thuật toán BM25."""
    fp = _corpus_fingerprint(ids)
    if fp not in _BM25_CACHE:
        tokenized_corpus = [_tokenize_vi(doc) for doc in docs]
        _BM25_CACHE.clear()
        _BM25_CACHE[fp] = (BM25Okapi(tokenized_corpus), ids, docs, metas)

    bm25, c_ids, c_docs, c_metas = _BM25_CACHE[fp]
    scores = bm25.get_scores(_tokenize_vi(query))
    k = min(top_k, len(c_ids))
    top_indices = np.argsort(scores)[::-1][:k]
    return [
        {
            "id": c_ids[idx],
            "text": c_docs[idx],
            "metadata": c_metas[idx],
            "score": float(scores[idx]),
        }
        for idx in top_indices
    ]


def retrieve_documents(
    query: str,
    method: str = "google_embedding",
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Truy xuất top-k đoạn văn bản liên quan nhất theo phương pháp tìm kiếm được chọn."""
    if method not in SUPPORTED_METHODS:
        raise ValueError(
            f"Không hỗ trợ phương pháp '{method}'. Chọn một trong: {', '.join(SUPPORTED_METHODS)}"
        )
    if not query.strip() or top_k <= 0:
        return []

    ids, docs, metas = load_corpus_chunks()
    if not ids:
        return []

    if method == "bm25":
        return _retrieve_bm25(query, ids, docs, metas, top_k)

    corpus_vecs = _load_or_build_embeddings(method, ids, docs)
    if method in _ST_MODEL_NAMES:
        query_vec = _get_st_model(method).encode([query], show_progress_bar=False)[0]
    else:
        query_vec = _embed_google_texts([query])[0]

    return _cosine_top_k(query_vec, corpus_vecs, ids, docs, metas, top_k)
