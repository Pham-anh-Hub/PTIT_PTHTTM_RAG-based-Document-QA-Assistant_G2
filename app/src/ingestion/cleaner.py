"""Làm sạch văn bản tiếng Việt: chuẩn hóa Unicode dựng sẵn (NFC), xóa ký tự rác và header/footer lặp."""

import re
import unicodedata
from collections import Counter

from src.ingestion.loader import RawDocument

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def clean_text(text: str) -> str:
    """Chuẩn hóa văn bản về NFC, xóa ký tự điều khiển và thu gọn khoảng trắng/dòng trống dư thừa."""
    normalized = unicodedata.normalize("NFC", text)
    normalized = _CONTROL_CHARS_RE.sub("", normalized)
    normalized = re.sub(r"[ \t]+", " ", normalized)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def remove_repeated_headers_footers(
    pages: list[RawDocument],
    min_repeat_ratio: float = 0.5,
) -> list[RawDocument]:
    """Loại bỏ dòng đầu/cuối trang lặp lại ở đa số trang của cùng một tài liệu PDF."""
    if len(pages) < 3:
        return pages

    first_lines: Counter[str] = Counter()
    last_lines: Counter[str] = Counter()
    split_pages: list[list[str]] = []

    for doc in pages:
        lines = [line.strip() for line in doc.text.splitlines() if line.strip()]
        split_pages.append(lines)
        if lines:
            first_lines[lines[0]] += 1
            last_lines[lines[-1]] += 1

    threshold = len(pages) * min_repeat_ratio
    repeated_headers = {line for line, count in first_lines.items() if count >= threshold}
    repeated_footers = {line for line, count in last_lines.items() if count >= threshold}

    cleaned_docs: list[RawDocument] = []
    for doc, lines in zip(pages, split_pages, strict=True):
        filtered = list(lines)
        if filtered and filtered[0] in repeated_headers:
            filtered = filtered[1:]
        if filtered and filtered[-1] in repeated_footers:
            filtered = filtered[:-1]
        cleaned_docs.append(RawDocument(text="\n".join(filtered).strip(), metadata=dict(doc.metadata)))

    return cleaned_docs
