"""Đọc văn bản và bảng biểu từ file .pdf (PyMuPDF) và .docx (python-docx), giữ metadata nguồn và số trang."""

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import docx
import pymupdf

_MIN_PDF_PAGE_CHARS = 30


@dataclass
class RawDocument:
    """Đại diện cho nội dung thô của một trang/tài liệu kèm metadata nguồn."""

    text: str
    metadata: dict[str, Any]


def load_pdf(path: Path, doc_group: str = "general") -> list[RawDocument]:
    """Trích xuất văn bản từng trang PDF kèm số trang; bỏ qua trang trắng hoặc trang ảnh scan rỗng."""
    docs: list[RawDocument] = []
    with pymupdf.open(path) as pdf:
        for idx, page in enumerate(pdf, start=1):
            text = (page.get_text("text") or "").strip()
            if len(text) < _MIN_PDF_PAGE_CHARS:
                continue
            docs.append(
                RawDocument(
                    text=text,
                    metadata={
                        "source": path.name,
                        "page": idx,
                        "doc_group": doc_group,
                        "doc_type": "pdf",
                    },
                )
            )
    return docs


def load_docx(path: Path, doc_group: str = "general") -> list[RawDocument]:
    """Trích xuất cả đoạn văn (paragraphs) và bảng biểu (tables) từ file DOCX."""
    document = docx.Document(path)
    parts: list[str] = []

    for para in document.paragraphs:
        text = para.text.strip()
        if text:
            parts.append(text)

    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
            if any(cells):
                parts.append(" | ".join(cells))

    combined = "\n".join(parts).strip()
    if not combined:
        return []

    return [
        RawDocument(
            text=combined,
            metadata={
                "source": path.name,
                "page": 1,
                "doc_group": doc_group,
                "doc_type": "docx",
            },
        )
    ]


def _infer_doc_group(path: Path, root: Path) -> str:
    """Suy ra nhóm tài liệu dựa trên thư mục con chứa file."""
    rel = path.relative_to(root)
    return rel.parts[0] if len(rel.parts) > 1 else "Sổ tay sinh viên"


def load_directory(
    root: Path,
    inventory_csv: Path | None = None,
) -> tuple[list[RawDocument], list[str]]:
    """Đọc toàn bộ file .pdf/.docx trong thư mục; nếu có inventory_csv thì chỉ giữ các file status=KEEP."""
    keep_files: set[str] | None = None
    if inventory_csv and inventory_csv.exists():
        keep_files = set()
        with inventory_csv.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row.get("status", "").strip().upper() == "KEEP":
                    keep_files.add(row["filename"].strip())

    docs: list[RawDocument] = []
    skipped: list[str] = []

    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name.startswith("~$"):
            continue
        suffix = path.suffix.lower()
        if suffix not in {".pdf", ".docx"}:
            continue

        if keep_files is not None and path.name not in keep_files:
            skipped.append(path.name)
            continue

        doc_group = _infer_doc_group(path, root)
        loaded = load_pdf(path, doc_group=doc_group) if suffix == ".pdf" else load_docx(path, doc_group=doc_group)
        if not loaded:
            skipped.append(path.name)
            continue
        docs.extend(loaded)

    return docs, skipped
