"""Kiểm thử đơn vị cho pipeline đọc, 
    làm sạch văn bản tiếng Việt và cắt đoạn (chunking)."""

import csv
import unicodedata
from pathlib import Path

import docx
import pymupdf

from src.ingestion.audit import audit_documents
from src.ingestion.chunker import DocumentChunk, chunk_documents, split_text
from src.ingestion.cleaner import clean_text, remove_repeated_headers_footers
from src.ingestion.loader import RawDocument, load_directory, load_docx, load_pdf
from src.ingestion.vector_store import (
    get_chroma_client,
    get_collection,
    query_collection,
    upsert_chunks,
)


def test_clean_text_normalizes_nfc_and_whitespace():
    """Đảm bảo văn bản NFD tiếng Việt được chuẩn hóa về NFC, xóa ký tự điều khiển và khoảng trắng thừa."""
    nfd_text = unicodedata.normalize("NFD", "Quy chế\x00   đào tạo\n\n\n\nPTIT")
    cleaned = clean_text(nfd_text)
    assert unicodedata.is_normalized("NFC", cleaned)
    assert cleaned == "Quy chế đào tạo\n\nPTIT"


def test_remove_repeated_headers_footers():
    """Đảm bảo dòng header/footer lặp lại ở đa số trang của cùng tài liệu được loại bỏ."""
    pages = [
        RawDocument(text="SỔ TAY SINH VIÊN PTIT 2025\nNội dung trang 1\nTrang 1/3", metadata={"page": 1}),
        RawDocument(text="SỔ TAY SINH VIÊN PTIT 2025\nNội dung trang 2\nTrang 1/3", metadata={"page": 2}),
        RawDocument(text="SỔ TAY SINH VIÊN PTIT 2025\nNội dung trang 3\nTrang 1/3", metadata={"page": 3}),
    ]
    cleaned_pages = remove_repeated_headers_footers(pages, min_repeat_ratio=0.5)
    assert len(cleaned_pages) == 3
    for doc in cleaned_pages:
        assert "SỔ TAY SINH VIÊN PTIT 2025" not in doc.text
        assert "Trang 1/3" not in doc.text
        assert "Nội dung trang" in doc.text


def test_load_pdf_skips_blank_pages_and_keeps_metadata(tmp_path: Path):
    """Đảm bảo load_pdf giữ đúng số trang (1-indexed), metadata và bỏ qua trang trắng/scan."""
    pdf_path = tmp_path / "sample.pdf"
    doc = pymupdf.open()
    page1 = doc.new_page()
    page1.insert_text((72, 72), "Quy che dao tao dai hoc chinh quy tai PTIT nam 2025.")
    doc.new_page()  # Trang 2 trống (mô phỏng trang scan không chữ)
    doc.save(pdf_path)
    doc.close()

    docs = load_pdf(pdf_path, doc_group="Quy che")
    assert len(docs) == 1
    assert docs[0].metadata["source"] == "sample.pdf"
    assert docs[0].metadata["page"] == 1
    assert docs[0].metadata["doc_group"] == "Quy che"
    assert "PTIT" in docs[0].text


def test_load_docx_extracts_paragraphs_and_tables(tmp_path: Path):
    """Đảm bảo load_docx trích xuất cả đoạn văn và nội dung bảng biểu (mẫu đơn)."""
    docx_path = tmp_path / "form.docx"
    document = docx.Document()
    document.add_paragraph("Đơn xin cấp bảng điểm")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Mã sinh viên"
    table.cell(0, 1).text = "B21DCCN001"
    document.save(docx_path)

    docs = load_docx(docx_path, doc_group="Mau don")
    assert len(docs) == 1
    assert "Đơn xin cấp bảng điểm" in docs[0].text
    assert "Mã sinh viên | B21DCCN001" in docs[0].text
    assert docs[0].metadata["source"] == "form.docx"


def test_load_directory_filters_by_inventory_keep(tmp_path: Path):
    """Đảm bảo load_directory chỉ nạp các file có status=KEEP khi truyền inventory_report.csv."""
    keep_doc = tmp_path / "keep.docx"
    drop_doc = tmp_path / "drop.docx"
    for p, content in [(keep_doc, "Tài liệu hợp lệ cần giữ lại để hỏi đáp."), (drop_doc, "Tài liệu bị loại.")]:
        d = docx.Document()
        d.add_paragraph(content)
        d.save(p)

    inv_csv = tmp_path / "inventory_report.csv"
    with inv_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "doc_group", "format", "pages", "has_text_layer", "status", "notes"])
        writer.writerow(["keep.docx", "Test", "docx", 1, True, "KEEP", ""])
        writer.writerow(["drop.docx", "Test", "docx", 1, True, "DROP_DUPLICATE", "Trung lap"])

    docs, skipped = load_directory(tmp_path, inventory_csv=inv_csv)
    assert len(docs) == 1
    assert docs[0].metadata["source"] == "keep.docx"
    assert "drop.docx" in skipped


def test_split_text_respects_chunk_size():
    """Đảm bảo hàm split_text chia văn bản dài thành các đoạn không vượt quá chunk_size."""
    long_text = "Sinh viên PTIT cần tuân thủ quy chế học vụ. " * 30
    chunks = split_text(long_text, chunk_size=200, chunk_overlap=40)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)


def test_chunk_documents_preserves_metadata_and_deterministic_ids():
    """Đảm bảo chunk_documents làm sạch text, giữ đủ metadata và sinh ID cố định."""
    docs = [
        RawDocument(
            text="Quy định học bổng   khuyến khích học tập. " * 10,
            metadata={"source": "sample.pdf", "page": 2, "doc_group": "Sổ tay", "doc_type": "pdf"},
        ),
        RawDocument(
            text="   ",
            metadata={"source": "empty.pdf", "page": 1, "doc_group": "Sổ tay", "doc_type": "pdf"},
        ),
    ]
    chunks = chunk_documents(docs, chunk_size=150, chunk_overlap=30)
    assert len(chunks) >= 2
    assert isinstance(chunks[0], DocumentChunk)
    assert chunks[0].id == "sample.pdf::p2::c0"
    assert chunks[1].id == "sample.pdf::p2::c1"
    assert chunks[0].metadata["source"] == "sample.pdf"
    assert chunks[0].metadata["page"] == 2
    assert chunks[0].metadata["chunk_index"] == 0


def test_audit_documents_flags_scan_pdf_and_keeps_valid_docx(tmp_path: Path):
    """Đảm bảo audit_documents phát hiện PDF rỗng/scan (DROP_SCAN) và giữ DOCX hợp lệ (KEEP)."""
    scan_pdf = tmp_path / "scan_empty.pdf"
    pdf = pymupdf.open()
    pdf.new_page()
    pdf.save(scan_pdf)
    pdf.close()

    valid_docx = tmp_path / "valid_guide.docx"
    d = docx.Document()
    d.add_paragraph("Hướng dẫn thủ tục hành chính dành cho sinh viên PTIT năm học 2025-2026 đầy đủ.")
    d.save(valid_docx)

    out_csv = tmp_path / "inventory_report.csv"
    rows = audit_documents(tmp_path, output_csv=out_csv)

    by_name = {r["filename"]: r for r in rows}
    assert by_name["scan_empty.pdf"]["status"] == "DROP_SCAN"
    assert by_name["valid_guide.docx"]["status"] == "KEEP"
    assert out_csv.exists()


def test_vector_store_upsert_is_idempotent_and_queries_metadata(tmp_path: Path):
    """Đảm bảo upsert_chunks không tạo bản sao khi nạp lại và query_collection trả đúng metadata."""
    client = get_chroma_client(persist_dir=tmp_path / "chroma_test")
    collection = get_collection(client, name="test_ptit_docs")

    chunks = [
        "Sinh viên đạt điểm rèn luyện loại xuất sắc được xét học bổng khuyến khích học tập.",
        "Quy trình đăng ký đồ án tốt nghiệp thực hiện trên cổng thông tin đào tạo.",
    ]
    metadatas = [
        {"source": "sotay.pdf", "page": 10, "doc_group": "Sổ tay", "chunk_index": 0},
        {"source": "thuctap.docx", "page": 1, "doc_group": "Thực tập", "chunk_index": 0},
    ]
    ids = ["sotay.pdf::p10::c0", "thuctap.docx::p1::c0"]

    added = upsert_chunks(chunks, metadatas, ids, collection=collection)
    assert added == 2
    assert collection.count() == 2

    # Nạp lại lần 2 với cùng ID: số lượng bản ghi phải giữ nguyên (idempotent)
    upsert_chunks(chunks, metadatas, ids, collection=collection)
    assert collection.count() == 2

    results = query_collection("xét học bổng khuyến khích", top_k=1, collection=collection)
    assert len(results) == 1
    assert results[0]["metadata"]["source"] == "sotay.pdf"
    assert results[0]["metadata"]["page"] == 10
