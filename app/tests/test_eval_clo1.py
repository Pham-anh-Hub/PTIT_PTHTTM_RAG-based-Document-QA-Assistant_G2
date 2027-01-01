"""Kiểm thử đơn vị cho thực nghiệm CLO1: Bước 1 (eval_retrieval) & Bước 2 (eval_ragas)."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.evaluation.eval_ragas import (
    SUPPORTED_LLMS,
    evaluate_rag_matrix,
    generate_answer_with_llm,
)
from src.evaluation.eval_retrieval import compute_retrieval_metrics, evaluate_retrievers


def test_compute_retrieval_metrics_hits_and_misses():
    retrieved = [
        {"id": "1", "text": "a", "metadata": {"source": "other.pdf", "page": 1}},
        {"id": "2", "text": "b", "metadata": {"source": "so_tay.pdf", "page": 11}},
        {"id": "3", "text": "c", "metadata": {"source": "so_tay.pdf", "page": 11}},
    ]
    m_hit = compute_retrieval_metrics(retrieved, source_file="So_Tay.pdf", page_number=11)
    assert m_hit["hit_rate"] == 1.0
    assert m_hit["mrr"] == 0.5
    assert abs(m_hit["precision"] - 2 / 3) < 1e-6

    m_miss = compute_retrieval_metrics(retrieved, source_file="khong_co.pdf", page_number=1)
    assert m_miss == {"hit_rate": 0.0, "mrr": 0.0, "precision": 0.0}


def test_evaluate_retrievers_writes_csv_and_logs_mlflow(tmp_path: Path):
    csv_path = tmp_path / "golden.csv"
    csv_path.write_text(
        "id,question,ground_truth,source_file,page_number\n"
        "Q01,Hỏi 1?,Đáp 1,so_tay.pdf,11\n"
        "Q02,Hỏi 2?,Đáp 2,datn.pdf,2\n",
        encoding="utf-8",
    )
    out_csv = tmp_path / "out.csv"

    def fake_retrieve(query: str, method: str = "bm25", top_k: int = 5):
        if "1" in query:
            return [{"id": "1", "text": "t", "metadata": {"source": "so_tay.pdf", "page": 11}}][:top_k]
        return [{"id": "2", "text": "t", "metadata": {"source": "other.pdf", "page": 99}}][:top_k]

    with (
        patch("src.evaluation.eval_retrieval.retrieve_documents", side_effect=fake_retrieve),
        patch("src.evaluation.eval_retrieval.mlflow.set_tracking_uri"),
        patch("src.evaluation.eval_retrieval.mlflow.set_experiment"),
        patch("src.evaluation.eval_retrieval.mlflow.start_run"),
        patch("src.evaluation.eval_retrieval.mlflow.log_params"),
        patch("src.evaluation.eval_retrieval.mlflow.log_metrics") as mock_log_metrics,
        patch("src.evaluation.eval_retrieval.mlflow.log_artifact"),
    ):
        df = evaluate_retrievers(
            methods=("bm25",),
            top_ks=(3,),
            dataset_path=csv_path,
            output_csv=out_csv,
            log_mlflow=True,
        )

    assert isinstance(df, pd.DataFrame)
    assert len(df) == 1
    assert df.iloc[0]["hit_rate"] == 0.5
    assert out_csv.exists()
    mock_log_metrics.assert_called_once()


def test_generate_answer_with_llm_supports_3_models_and_rejects_invalid():
    assert set(SUPPORTED_LLMS) == {"gemini", "llama3", "mistral"}
    with pytest.raises(ValueError, match="Không hỗ trợ"):
        generate_answer_with_llm("Hỏi?", "Ngữ cảnh", llm_name="unknown_llm")

    fake_settings = SimpleNamespace(gemini_api_key="g-key", groq_api_key="q-key", hf_token="h-key")
    fake_gemini = MagicMock()
    fake_gemini.models.generate_content.return_value = SimpleNamespace(text="Đáp án Gemini")

    fake_groq = MagicMock()
    fake_groq.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Đáp án Groq"))]
    )

    with (
        patch("src.evaluation.eval_ragas.get_settings", return_value=fake_settings),
        patch("src.evaluation.eval_ragas.genai.Client", return_value=fake_gemini),
        patch("src.evaluation.eval_ragas.Groq", return_value=fake_groq),
    ):
        ans_g, lat_g = generate_answer_with_llm("Hỏi?", "Ngữ cảnh", llm_name="gemini")
        ans_l, lat_l = generate_answer_with_llm("Hỏi?", "Ngữ cảnh", llm_name="llama3")
        ans_m, lat_m = generate_answer_with_llm("Hỏi?", "Ngữ cảnh", llm_name="mistral")

    assert ans_g == "Đáp án Gemini" and lat_g >= 0.0
    assert ans_l == "Đáp án Groq" and lat_l >= 0.0
    assert ans_m == "Đáp án Groq" and lat_m >= 0.0


def test_evaluate_rag_matrix_logs_ragas_and_writes_csv(tmp_path: Path):
    csv_path = tmp_path / "golden.csv"
    csv_path.write_text(
        "id,question,ground_truth,source_file,page_number\n"
        "Q01,Hỏi 1?,Đáp 1,so_tay.pdf,11\n",
        encoding="utf-8",
    )
    out_csv = tmp_path / "ragas_summary.csv"

    fake_docs = [{"id": "1", "text": "Nội dung chuẩn", "metadata": {"source": "so_tay.pdf", "page": 11}}]
    fake_ragas = {
        "faithfulness": 0.9,
        "answer_relevancy": 0.85,
        "context_precision": 0.8,
        "context_recall": 0.95,
    }

    with (
        patch("src.evaluation.eval_ragas.retrieve_documents", return_value=fake_docs),
        patch("src.evaluation.eval_ragas.generate_answer_with_llm", return_value=("Câu trả lời", 120.0)),
        patch("src.evaluation.eval_ragas.run_ragas_scoring", return_value=fake_ragas),
        patch("src.evaluation.eval_ragas.mlflow.set_tracking_uri"),
        patch("src.evaluation.eval_ragas.mlflow.set_experiment"),
        patch("src.evaluation.eval_ragas.mlflow.start_run"),
        patch("src.evaluation.eval_ragas.mlflow.log_params"),
        patch("src.evaluation.eval_ragas.mlflow.log_metrics") as mock_log_metrics,
        patch("src.evaluation.eval_ragas.mlflow.log_artifact"),
    ):
        df = evaluate_rag_matrix(
            retrievers=("bm25",),
            llms=("gemini", "llama3"),
            top_k=4,
            sleep_seconds=0.0,
            dataset_path=csv_path,
            output_csv=out_csv,
            log_mlflow=True,
        )

    assert len(df) == 2
    assert {"faithfulness", "answer_relevancy", "context_precision", "context_recall"}.issubset(df.columns)
    assert out_csv.exists()
    assert mock_log_metrics.call_count == 2
