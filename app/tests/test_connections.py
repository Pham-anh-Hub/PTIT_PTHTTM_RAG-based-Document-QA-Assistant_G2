"""Kiểm thử đơn vị (có mock SDK) cho script kiểm tra kết nối API & MLflow (G1-07)."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from scripts.test_llm_connections import (
    ConnectionResult,
    check_gemini_chat,
    check_google_embedding,
    check_groq_llama,
    check_mistral,
    check_mlflow,
)


def _fake_settings(**overrides):
    defaults = {
        "gemini_api_key": "dummy-gemini",
        "groq_api_key": "dummy-groq",
        "hf_token": "dummy-hf",
        "mlflow_tracking_uri": "http://127.0.0.1:5000",
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def test_missing_keys_return_fail_without_raising():
    """Đảm bảo thiếu API key trả về ok=False và không làm crash 
        chương trình."""
    empty = _fake_settings(gemini_api_key="", groq_api_key="", hf_token="")
    with patch("scripts.test_llm_connections.get_settings", return_value=empty):
        assert check_gemini_chat().ok is False
        assert check_google_embedding().ok is False
        assert check_groq_llama().ok is False
        assert check_mistral().ok is False


def test_gemini_and_groq_checks_succeed_with_mocked_sdks():
    """Đảm bảo check_gemini_chat, check_google_embedding 
        và check_groq_llama trả về ok=True khi SDK hợp lệ."""
    fake_gemini_client = MagicMock()
    fake_gemini_client.models.generate_content.return_value = SimpleNamespace(text="Xin chào PTIT")
    fake_gemini_client.models.embed_content.return_value = SimpleNamespace(
        embeddings=[SimpleNamespace(values=[0.1, 0.2, 0.3])]
    )

    fake_groq_client = MagicMock()
    fake_groq_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="OK"))]
    )

    with (
        patch("scripts.test_llm_connections.get_settings", return_value=_fake_settings()),
        patch("scripts.test_llm_connections.genai.Client", return_value=fake_gemini_client),
        patch("scripts.test_llm_connections.Groq", return_value=fake_groq_client),
    ):
        r1 = check_gemini_chat()
        r2 = check_google_embedding()
        r3 = check_groq_llama()

    assert isinstance(r1, ConnectionResult) and r1.ok is True
    assert r2.ok is True and "dim=3" in r2.detail
    assert r3.ok is True


def test_mlflow_check_logs_smoke_run_with_mock():
    """Đảm bảo check_mlflow gọi set_tracking_uri, set_experiment và start_run."""
    mock_run = MagicMock()
    mock_run.__enter__.return_value = SimpleNamespace(info=SimpleNamespace(run_id="run-123"))
    mock_run.__exit__.return_value = False

    with (
        patch("scripts.test_llm_connections.get_settings", return_value=_fake_settings()),
        patch("scripts.test_llm_connections.mlflow.set_tracking_uri") as set_uri,
        patch("scripts.test_llm_connections.mlflow.set_experiment") as set_exp,
        patch("scripts.test_llm_connections.mlflow.start_run", return_value=mock_run),
        patch("scripts.test_llm_connections.mlflow.log_param"),
        patch("scripts.test_llm_connections.mlflow.log_metric"),
    ):
        res = check_mlflow()

    set_uri.assert_called_once_with("http://127.0.0.1:5000")
    set_exp.assert_called_once_with("PTIT-RAG-Evaluation")
    assert res.ok is True
    assert "run-123" in res.detail
