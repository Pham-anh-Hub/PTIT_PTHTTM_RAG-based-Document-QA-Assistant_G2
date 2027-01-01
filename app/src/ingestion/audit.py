"""Kiểm kê, đánh giá chất lượng và lọc kho tài liệu gốc (G1-04) để xuất inventory_report.csv."""

import csv
from pathlib import Path
from typing import Any

import pymupdf

from src.ingestion.cleaner import clean_text
from src.ingestion.loader import _infer_doc_group, load_docx

_MIN_AVG_CHARS_PER_PAGE = 50.0
_DUPLICATE_JACCARD_THRESHOLD = 0.85

_FIELDNAMES = [
    "filename",
    "doc_group",
    "format",
    "pages",
    "total_chars",
    "avg_chars_per_page",
    "has_text_layer",
    "status",
    "notes",
]


def _word_shingles(text: str, k: int = 3) -> set[str]:
    """Tạo tập n-gram từ để so sánh độ trùng lặp nội dung giữa các văn bản."""
    words = clean_text(text).lower().split()
    if len(words) < k:
        return set(words)
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


def _jaccard_similarity(a: set[str], b: set[str]) -> float:
    """Tính độ tương đồng Jaccard giữa hai tập shingle."""
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def audit_documents(root: Path, output_csv: Path | None = None) -> list[dict[str, Any]]:
    """Quét toàn bộ .pdf/.docx trong thư mục, phát hiện file scan/trùng lặp và xuất CSV báo cáo."""
    rows: list[dict[str, Any]] = []
    shingles_by_name: dict[str, set[str]] = {}

    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name.startswith("~$"):
            continue
        suffix = path.suffix.lower()
        if suffix not in {".pdf", ".docx"}:
            continue

        doc_group = _infer_doc_group(path, root)
        fmt = suffix.lstrip(".")

        if suffix == ".pdf":
            with pymupdf.open(path) as pdf:
                pages = len(pdf)
                texts = [(p.get_text("text") or "").strip() for p in pdf]
            combined = "\n".join(t for t in texts if t)
        else:
            docs = load_docx(path, doc_group=doc_group)
            combined = "\n".join(d.text for d in docs)
            pages = 1

        total_chars = len(combined)
        avg_chars = round(total_chars / max(pages, 1), 1)
        has_text = avg_chars >= _MIN_AVG_CHARS_PER_PAGE and total_chars > 0

        status = "KEEP"
        notes = ""
        if not has_text:
            status = "DROP_SCAN"
            notes = f"Trung binh {avg_chars} ky tu/trang (< {_MIN_AVG_CHARS_PER_PAGE}), nghi ngo file scan/anh."
        else:
            shingles_by_name[path.name] = _word_shingles(combined)

        rows.append(
            {
                "filename": path.name,
                "doc_group": doc_group,
                "format": fmt,
                "pages": pages,
                "total_chars": total_chars,
                "avg_chars_per_page": avg_chars,
                "has_text_layer": has_text,
                "status": status,
                "notes": notes,
            }
        )

    # Kiểm tra trùng lặp giữa các file KEEP (ưu tiên giữ .docx nếu trùng > 85% với .pdf)
    keep_indices = [i for i, r in enumerate(rows) if r["status"] == "KEEP"]
    for idx_a_pos, i in enumerate(keep_indices):
        if rows[i]["status"] != "KEEP":
            continue
        for j in keep_indices[idx_a_pos + 1 :]:
            if rows[j]["status"] != "KEEP":
                continue
            sim = _jaccard_similarity(
                shingles_by_name.get(rows[i]["filename"], set()),
                shingles_by_name.get(rows[j]["filename"], set()),
            )
            if sim >= _DUPLICATE_JACCARD_THRESHOLD:
                # Ưu tiên giữ bản .docx (hoặc bản nhiều ký tự hơn)
                if rows[i]["format"] == "pdf" and rows[j]["format"] == "docx":
                    drop_idx, keep_idx = i, j
                elif rows[j]["format"] == "pdf" and rows[i]["format"] == "docx" or rows[i]["total_chars"] >= rows[j]["total_chars"]:
                    drop_idx, keep_idx = j, i
                else:
                    drop_idx, keep_idx = i, j

                rows[drop_idx]["status"] = "DROP_DUPLICATE"
                rows[drop_idx]["notes"] = (
                    f"Trung lap {sim:.0%} noi dung voi {rows[keep_idx]['filename']}."
                )
                if drop_idx == i:
                    break

    if output_csv is not None:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        with output_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=_FIELDNAMES)
            writer.writeheader()
            writer.writerows(rows)

    return rows
