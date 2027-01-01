"""Kiểm thử đơn vị cho luồng RAG Baseline Streaming (G1-09)."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from src.rag_baseline import (
    format_context,
    load_sample_questions,
    load_system_prompt,
    run_baseline,
    stream_baseline,
)


def test_load_system_prompt_reads_yaml_and_falls_back(tmp_path: Path):
    prompt_file = tmp_path / "prompt.yaml"
    prompt_file.write_text('system_prompt: "Trả lời ngắn gọn [Tên file - Trang X]"', encoding="utf-8")
    assert "Trả lời ngắn gọn" in load_system_prompt(prompt_file)

    missing = tmp_path / "missing.yaml"
    fallback = load_system_prompt(missing)
    assert "[Tên file - Trang X]" in fallback


def test_format_context_includes_source_and_page():
    results = [
        {
            "id": "1",
            "text": "Sinh viên phải tham gia tối thiểu 80% số giờ lên lớp.",
            "metadata": {"source": "So tay sinh vien.pdf", "page": 12},
            "distance": 0.1,
        }
    ]
    ctx = format_context(results)
    assert "[So tay sinh vien.pdf - Trang 12]" in ctx
    assert "80% số giờ lên lớp" in ctx


def test_stream_baseline_handles_empty_question_and_missing_key():
    assert "Vui lòng nhập câu hỏi" in "".join(stream_baseline("   "))

    empty_settings = SimpleNamespace(gemini_api_key="")
    with patch("src.rag_baseline.get_settings", return_value=empty_settings):
        msg = "".join(stream_baseline("Điều kiện dự thi là gì?"))
    assert "GEMINI_API_KEY" in msg


def test_stream_baseline_handles_empty_chromadb():
    fake_settings = SimpleNamespace(gemini_api_key="dummy-key")
    with (
        patch("src.rag_baseline.get_settings", return_value=fake_settings),
        patch("src.rag_baseline.query_collection", return_value=[]),
    ):
        msg = "".join(stream_baseline("Câu hỏi bất kỳ"))
    assert "Chưa có dữ liệu" in msg or "không tìm thấy" in msg.lower()


def test_stream_and_run_baseline_yields_gemini_chunks():
    fake_settings = SimpleNamespace(gemini_api_key="dummy-key")
    fake_docs = [
        {"id": "1", "text": "Học bổng loại khá 100%.", "metadata": {"source": "so_tay.pdf", "page": 5}}
    ]
    fake_client = MagicMock()
    fake_client.models.generate_content_stream.return_value = [
        SimpleNamespace(text="Theo tài liệu, "),
        SimpleNamespace(text=None),
        SimpleNamespace(text="học bổng loại khá là 100% [so_tay.pdf - Trang 5]."),
    ]

    with (
        patch("src.rag_baseline.get_settings", return_value=fake_settings),
        patch("src.rag_baseline.query_collection", return_value=fake_docs) as mock_query,
        patch("src.rag_baseline.genai.Client", return_value=fake_client),
    ):
        chunks = list(stream_baseline("Học bổng loại khá?", top_k=4))
        full = run_baseline("Học bổng loại khá?", top_k=4)

    mock_query.assert_called_with("Học bổng loại khá?", top_k=4)
    assert chunks == ["Theo tài liệu, ", "học bổng loại khá là 100% [so_tay.pdf - Trang 5]."]
    assert full == "Theo tài liệu, học bổng loại khá là 100% [so_tay.pdf - Trang 5]."


def test_load_sample_questions_limits_rows(tmp_path: Path):
    csv_file = tmp_path / "golden.csv"
    csv_file.write_text(
        "id,question,ground_truth,source_file,page_number\n"
        "Q01,Hỏi 1?,Đáp 1,a.pdf,1\n"
        "Q02,Hỏi 2?,Đáp 2,b.pdf,2\n"
        "Q03,Hỏi 3?,Đáp 3,c.pdf,3\n",
        encoding="utf-8",
    )
    rows = load_sample_questions(csv_file, limit=2)
    assert len(rows) == 2
    assert rows[0]["id"] == "Q01"
