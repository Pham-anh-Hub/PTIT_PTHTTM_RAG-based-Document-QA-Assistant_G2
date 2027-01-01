"""Script chạy thử luồng RAG cơ bản dạng streaming qua dòng lệnh (Baseline RAG - G1-09)."""

import argparse
import csv
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import yaml
from google import genai

from src.config import get_settings
from src.ingestion.vector_store import query_collection

_DEFAULT_PROMPT_PATH = Path("prompts/system_prompt_v1.yaml")
_DEFAULT_SYSTEM_PROMPT = (
    "Bạn là trợ lý ảo hỗ trợ thông tin cho sinh viên Học viện Công nghệ Bưu chính Viễn thông (PTIT).\n"
    "Hãy trả lời các câu hỏi được hỏi dựa trên các đoạn tài liệu được cung cấp bên dưới bên trong folder \Document_Files.\n"
    "Trong trường hợp câu hỏi không rõ ràng, hay nguồn tài liệu không thể trả lời, thì hãy trả lời rằng thông tin chưa được cung cấp trong các tài liệu tuyệt đối không được bịa đặt thông tin ngoài.\n"
    "Luôn ghi rõ nguồn trích dẫn theo định dạng [Tên file - Trang X]."
)


def load_system_prompt(prompt_path: Path | None = None) -> str:
    """Nạp System Prompt v1 từ file YAML, fallback về prompt mặc định nếu thiếu file."""
    target = prompt_path or _DEFAULT_PROMPT_PATH
    try:
        data = yaml.safe_load(target.read_text(encoding="utf-8")    )
        if isinstance(data, dict) and data.get("system_prompt"):
            return str(data["system_prompt"]).strip()
    except (OSError, yaml.YAMLError):
        pass
    return _DEFAULT_SYSTEM_PROMPT


def format_context(results: list[dict[str, Any]]) -> str:
    """Định dạng danh sách đoạn văn bản truy vấn từ ChromaDB kèm nhãn [Tên file - Trang X]."""
    blocks: list[str] = []
    for item in results:
        meta = item.get("metadata") or {}
        source = meta.get("source") or meta.get("source_file") or meta.get("filename") or "unknown"
        page = meta.get("page") or meta.get("page_number") or "?"
        text = str(item.get("text") or "").strip()
        blocks.append(f"[{source} - Trang {page}]\n{text}")
    return "\n\n".join(blocks)


_CANDIDATE_MODELS = ("gemini-2.5-flash", "gemini-3.5-flash", "gemini-3.5-flash-lite")
_DEFAULT_GOLDEN_PATH = Path("data/golden_dataset.csv")


def stream_baseline(question: str, top_k: int = 4) -> Iterator[str]:
    """Truy vấn ChromaDB (top-k) và stream câu trả lời từ Gemini 2.5 Flash."""
    cleaned_question = question.strip()
    if not cleaned_question:
        yield "Vui lòng nhập câu hỏi hợp lệ."
        return

    settings = get_settings()
    if not settings.gemini_api_key:
        yield "Thiếu GEMINI_API_KEY trong file .env. Vui lòng cấu hình trước khi chạy."
        return

    docs = query_collection(cleaned_question, top_k=top_k)
    if not docs:
        yield "Chưa có dữ liệu trong ChromaDB hoặc không tìm thấy đoạn tài liệu phù hợp."
        return

    system_prompt = load_system_prompt()
    context = format_context(docs)
    full_prompt = (
        f"{system_prompt}\n\n"
        f"### Ngữ cảnh tài liệu:\n{context}\n\n"
        f"### Câu hỏi sinh viên:\n{cleaned_question}\n\n"
        "### Trả lời:"
    )

    client = genai.Client(api_key=settings.gemini_api_key)
    last_error: Exception | None = None
    for model_name in _CANDIDATE_MODELS:
        try:
            response_stream = client.models.generate_content_stream(
                model=model_name,
                contents=full_prompt,
            )
            for chunk in response_stream:
                text = getattr(chunk, "text", None)
                if text:
                    yield text
            return
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if "404" in str(exc) or "NOT_FOUND" in str(exc):
                continue
            yield f"Lỗi khi gọi Gemini ({model_name}): {exc}"
            return
    yield f"Không gọi được model Gemini nào khả dụng: {last_error}"


def run_baseline(question: str, top_k: int = 4) -> str:
    """Truy vấn nhanh từ ChromaDB và gom toàn bộ câu trả lời stream thành chuỗi."""
    return "".join(stream_baseline(question, top_k=top_k))


def load_sample_questions(csv_path: Path | None = None, limit: int = 5) -> list[dict[str, str]]:
    """Đọc tối đa `limit` câu hỏi mẫu đầu tiên từ golden_dataset.csv."""
    target = csv_path or _DEFAULT_GOLDEN_PATH
    with target.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows: list[dict[str, str]] = []
        for row in reader:
            rows.append(dict(row))
            if len(rows) >= limit:
                break
        return rows


def _stream_to_console(question: str, top_k: int = 4) -> None:
    """In từng chunk câu trả lời ra terminal theo dạng stream."""
    for chunk in stream_baseline(question, top_k=top_k):
        print(chunk, end="", flush=True)
    print()


def main(argv: list[str] | None = None) -> int:
    """Điểm vào CLI hỗ trợ chế độ tương tác và chạy thử tập mẫu golden_dataset.csv."""
    parser = argparse.ArgumentParser(description="Baseline RAG CLI (G1-09) với streaming output.")
    parser.add_argument(
        "--eval-sample",
        type=int,
        default=None,
        help="Chạy thử N câu hỏi đầu trong data/golden_dataset.csv (ví dụ: --eval-sample 5).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=4,
        help="Số đoạn văn bản truy vấn từ ChromaDB (mặc định: 4).",
    )
    args = parser.parse_args(argv)

    if args.eval_sample is not None and args.eval_sample > 0:
        samples = load_sample_questions(limit=args.eval_sample)
        for idx, row in enumerate(samples, start=1):
            qid = row.get("id", f"Q{idx}")
            question = row.get("question", "")
            print(f"\n[{idx}/{len(samples)} - {qid}] Câu hỏi: {question}")
            print("Trả lời (stream): ", end="", flush=True)
            _stream_to_console(question, top_k=args.top_k)
            print(
                f"Đáp án chuẩn ({row.get('source_file', '?')} - Trang {row.get('page_number', '?')}): "
                f"{row.get('ground_truth', '')}"
            )
        return 0

    print("Baseline RAG CLI (gõ 'exit' hoặc 'quit' để thoát).")
    while True:
        try:
            question = input("\nNhập câu hỏi: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        print("Trả lời: ", end="", flush=True)
        _stream_to_console(question, top_k=args.top_k)
    return 0


_DEFAULT_PROMPT_PATH = Path("prompts/system_prompt_v1.yaml")
_DEFAULT_SYSTEM_PROMPT = (
    "Bạn là trợ lý ảo hỗ trợ sinh viên Học viện Công nghệ Bưu chính Viễn thông (PTIT).\n"
    "Hãy trả lời câu hỏi dựa trên các đoạn tài liệu được cung cấp bên dưới.\n"
    "Luôn ghi rõ nguồn trích dẫn theo định dạng [Tên file - Trang X]."
)


def load_system_prompt(prompt_path: Path | None = None) -> str:
    """Nạp System Prompt v1 từ file YAML, fallback về prompt mặc định nếu thiếu file."""
    target = prompt_path or _DEFAULT_PROMPT_PATH
    try:
        data = yaml.safe_load(target.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("system_prompt"):
            return str(data["system_prompt"]).strip()
    except (OSError, yaml.YAMLError):
        pass
    return _DEFAULT_SYSTEM_PROMPT


def format_context(results: list[dict[str, Any]]) -> str:
    """Định dạng danh sách đoạn văn bản truy vấn từ ChromaDB kèm nhãn [Tên file - Trang X]."""
    blocks: list[str] = []
    for item in results:
        meta = item.get("metadata") or {}
        source = meta.get("source") or meta.get("source_file") or meta.get("filename") or "unknown"
        page = meta.get("page") or meta.get("page_number") or "?"
        text = str(item.get("text") or "").strip()
        blocks.append(f"[{source} - Trang {page}]\n{text}")
    return "\n\n".join(blocks)


_CANDIDATE_MODELS = ("gemini-2.5-flash", "gemini-3.5-flash", "gemini-3.5-flash-lite")
_DEFAULT_GOLDEN_PATH = Path("data/golden_dataset.csv")


def stream_baseline(question: str, top_k: int = 4) -> Iterator[str]:
    """Truy vấn ChromaDB (top-k) và stream câu trả lời từ Gemini 2.5 Flash."""
    cleaned_question = question.strip()
    if not cleaned_question:
        yield "Vui lòng nhập câu hỏi hợp lệ."
        return

    settings = get_settings()
    if not settings.gemini_api_key:
        yield "Thiếu GEMINI_API_KEY trong file .env. Vui lòng cấu hình trước khi chạy."
        return

    docs = query_collection(cleaned_question, top_k=top_k)
    if not docs:
        yield "Chưa có dữ liệu trong ChromaDB hoặc không tìm thấy đoạn tài liệu phù hợp."
        return

    system_prompt = load_system_prompt()
    context = format_context(docs)
    full_prompt = (
        f"{system_prompt}\n\n"
        f"### Ngữ cảnh tài liệu:\n{context}\n\n"
        f"### Câu hỏi sinh viên:\n{cleaned_question}\n\n"
        "### Trả lời:"
    )

    client = genai.Client(api_key=settings.gemini_api_key)
    last_error: Exception | None = None
    for model_name in _CANDIDATE_MODELS:
        try:
            response_stream = client.models.generate_content_stream(
                model=model_name,
                contents=full_prompt,
            )
            for chunk in response_stream:
                text = getattr(chunk, "text", None)
                if text:
                    yield text
            return
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if "404" in str(exc) or "NOT_FOUND" in str(exc):
                continue
            yield f"Lỗi khi gọi Gemini ({model_name}): {exc}"
            return
    yield f"Không gọi được model Gemini nào khả dụng: {last_error}"


def run_baseline(question: str, top_k: int = 4) -> str:
    """Truy vấn nhanh từ ChromaDB và gom toàn bộ câu trả lời stream thành chuỗi."""
    return "".join(stream_baseline(question, top_k=top_k))


def load_sample_questions(csv_path: Path | None = None, limit: int = 5) -> list[dict[str, str]]:
    """Đọc tối đa `limit` câu hỏi mẫu đầu tiên từ golden_dataset.csv."""
    target = csv_path or _DEFAULT_GOLDEN_PATH
    with target.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows: list[dict[str, str]] = []
        for row in reader:
            rows.append(dict(row))
            if len(rows) >= limit:
                break
        return rows


def _stream_to_console(question: str, top_k: int = 4) -> None:
    """In từng chunk câu trả lời ra terminal theo dạng stream."""
    for chunk in stream_baseline(question, top_k=top_k):
        print(chunk, end="", flush=True)
    print()


def main(argv: list[str] | None = None) -> int:
    """Điểm vào CLI hỗ trợ chế độ tương tác và chạy thử tập mẫu golden_dataset.csv."""
    parser = argparse.ArgumentParser(description="Baseline RAG CLI (G1-09) với streaming output.")
    parser.add_argument(
        "--eval-sample",
        type=int,
        default=None,
        help="Chạy thử N câu hỏi đầu trong data/golden_dataset.csv (ví dụ: --eval-sample 5).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=4,
        help="Số đoạn văn bản truy vấn từ ChromaDB (mặc định: 4).",
    )
    args = parser.parse_args(argv)

    if args.eval_sample is not None and args.eval_sample > 0:
        samples = load_sample_questions(limit=args.eval_sample)
        for idx, row in enumerate(samples, start=1):
            qid = row.get("id", f"Q{idx}")
            question = row.get("question", "")
            print(f"\n[{idx}/{len(samples)} - {qid}] Câu hỏi: {question}")
            print("Trả lời (stream): ", end="", flush=True)
            _stream_to_console(question, top_k=args.top_k)
            print(
                f"Đáp án chuẩn ({row.get('source_file', '?')} - Trang {row.get('page_number', '?')}): "
                f"{row.get('ground_truth', '')}"
            )
        return 0

    print("Baseline RAG CLI (gõ 'exit' hoặc 'quit' để thoát).")
    while True:
        try:
            question = input("\nNhập câu hỏi: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        print("Trả lời: ", end="", flush=True)
        _stream_to_console(question, top_k=args.top_k)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
