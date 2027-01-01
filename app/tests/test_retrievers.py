"""Kiểm thử đơn vị cho 4 bộ tìm kiếm (G2-01A): BM25, Vietnamese-Bi-Encoder, BGE-M3, Google Embedding."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.retrieval.retrievers import SUPPORTED_METHODS, retrieve_documents


def _fake_corpus():
    ids = ["doc-1", "doc-2", "doc-3"]
    docs = [
        "Quy định học bổng khuyến khích học tập loại khá và giỏi của PTIT.",
        "Hướng dẫn thủ tục bảo lưu kết quả học tập và xin nghỉ học tạm thời.",
        "Quy chế thực tập tốt nghiệp và đồ án tốt nghiệp dành cho sinh viên năm cuối.",
    ]
    metas = [
        {"source": "so_tay.pdf", "page": 10},
        {"source": "thu_tuc.pdf", "page": 4},
        {"source": "datn.pdf", "page": 2},
    ]
    return ids, docs, metas


def test_retrieve_documents_rejects_unknown_method():
    assert set(SUPPORTED_METHODS) == {
        "bm25",
        "vietnamese_bi_encoder",
        "bge_m3",
        "google_embedding",
    }
    with pytest.raises(ValueError, match="Không hỗ trợ"):
        retrieve_documents("học bổng", method="invalid_method")


def test_bm25_retriever_ranks_matching_document_first():
    with patch("src.retrieval.retrievers.load_corpus_chunks", return_value=_fake_corpus()):
        results = retrieve_documents("học bổng khuyến khích", method="bm25", top_k=2)

    assert len(results) == 2
    assert results[0]["id"] == "doc-1"
    assert results[0]["metadata"]["source"] == "so_tay.pdf"
    assert isinstance(results[0]["score"], float)


def test_sentence_transformer_retriever_uses_cache(tmp_path: Path):
    fake_model = MagicMock()
    # 3 corpus docs + 1 query call
    fake_model.encode.side_effect = [
        np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]], dtype=np.float32),
        np.array([[0.0, 1.0]], dtype=np.float32),
        np.array([[1.0, 0.0]], dtype=np.float32),
    ]

    with (
        patch("src.retrieval.retrievers.load_corpus_chunks", return_value=_fake_corpus()),
        patch("src.retrieval.retrievers._CACHE_DIR", tmp_path),
        patch("src.retrieval.retrievers._get_st_model", return_value=fake_model),
    ):
        res1 = retrieve_documents("bảo lưu", method="vietnamese_bi_encoder", top_k=1)
        res2 = retrieve_documents("học bổng", method="vietnamese_bi_encoder", top_k=1)

    assert res1[0]["id"] == "doc-2"
    assert res2[0]["id"] == "doc-1"
    assert (tmp_path / "emb_vietnamese_bi_encoder.npz").exists()


def test_google_embedding_retriever_uses_cache(tmp_path: Path):
    fake_settings = SimpleNamespace(gemini_api_key="dummy-key")
    fake_client = MagicMock()
    fake_client.models.embed_content.side_effect = [
        SimpleNamespace(
            embeddings=[
                SimpleNamespace(values=[1.0, 0.0]),
                SimpleNamespace(values=[0.0, 1.0]),
                SimpleNamespace(values=[0.2, 0.2]),
            ]
        ),
        SimpleNamespace(embeddings=[SimpleNamespace(values=[0.0, 1.0])]),
    ]

    with (
        patch("src.retrieval.retrievers.get_settings", return_value=fake_settings),
        patch("src.retrieval.retrievers.load_corpus_chunks", return_value=_fake_corpus()),
        patch("src.retrieval.retrievers._CACHE_DIR", tmp_path),
        patch("src.retrieval.retrievers.genai.Client", return_value=fake_client),
    ):
        results = retrieve_documents("thủ tục bảo lưu", method="google_embedding", top_k=2)

    assert len(results) == 2
    assert results[0]["id"] == "doc-2"
    assert (tmp_path / "emb_google_embedding.npz").exists()
