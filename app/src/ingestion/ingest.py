"""Script CLI nạp toàn bộ tài liệu KEEP vào ChromaDB và kiểm thử truy vấn 5 từ khóa mẫu (G1-06)."""

from collections import defaultdict
from pathlib import Path

from chromadb.api.models.Collection import Collection

from src.config import get_settings
from src.ingestion.chunker import chunk_documents
from src.ingestion.cleaner import remove_repeated_headers_footers
from src.ingestion.loader import RawDocument, load_directory
from src.ingestion.vector_store import (
    get_chroma_client,
    get_collection,
    query_collection,
    upsert_chunks,
)

DEFAULT_TEST_QUERIES = [
    "học bổng",
    "đồ án tốt nghiệp",
    "bảo lưu",
    "đăng ký học phần",
    "đơn xin cấp bảng điểm",
]


def _clean_pdf_headers_by_source(docs: list[RawDocument]) -> list[RawDocument]:
    """Nhóm các trang PDF theo từng file nguồn để xóa header/footer lặp lại."""
    pdf_groups: dict[str, list[RawDocument]] = defaultdict(list)
    non_pdfs: list[RawDocument] = []

    for doc in docs:
        if doc.metadata.get("doc_type") == "pdf":
            pdf_groups[str(doc.metadata.get("source", ""))].append(doc)
        else:
            non_pdfs.append(doc)

    cleaned: list[RawDocument] = list(non_pdfs)
    for pages in pdf_groups.values():
        cleaned.extend(remove_repeated_headers_footers(pages))
    return cleaned


def run_ingestion(
    doc_dir: Path = Path("../Document_Files"),
    inventory_csv: Path = Path("data/inventory_report.csv"),
    persist_dir: Path = Path("data/chroma_db"),
) -> tuple[Collection, int]:
    """Đọc file KEEP, làm sạch, cắt đoạn và upsert vào ChromaDB persistent."""
    settings = get_settings()
    docs, skipped = load_directory(doc_dir, inventory_csv=inventory_csv)
    cleaned_docs = _clean_pdf_headers_by_source(docs)
    chunks = chunk_documents(
        cleaned_docs,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )

    client = get_chroma_client(persist_dir=persist_dir)
    collection = get_collection(client, name=settings.chroma_collection)

    total = upsert_chunks(
        chunks=[c.text for c in chunks],
        metadatas=[c.metadata for c in chunks],
        ids=[c.id for c in chunks],
        collection=collection,
    )
    print(f"Đã nạp {total} chunks từ {len(docs)} trang/tài liệu KEEP (bỏ qua {len(skipped)} file).")
    print(f"Tổng số bản ghi hiện có trong ChromaDB ({collection.name}): {collection.count()}")
    return collection, total


def test_query(collection: Collection, queries: list[str] | None = None, top_k: int = 3) -> None:
    """Chạy kiểm tra truy vấn thử nghiệm trên ChromaDB với các từ khóa thực tế."""
    for q in queries or DEFAULT_TEST_QUERIES:
        results = query_collection(q, top_k=top_k, collection=collection)
        print(f"\n--- Từ khóa: '{q}' ---")
        for i, item in enumerate(results, start=1):
            meta = item["metadata"]
            snippet = item["text"][:140].replace("\n", " ")
            print(f"  {i}. [{meta.get('source')} - Trang {meta.get('page')}] {snippet}...")


if __name__ == "__main__":
    col, _ = run_ingestion()
    test_query(col)
