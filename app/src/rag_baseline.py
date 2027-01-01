"""Script chạy thử luồng RAG cơ bản qua dòng lệnh (Baseline RAG - G1-09) trước khi tối ưu ở Giai đoạn 2."""


def run_baseline(question: str) -> str:
    """Truy vấn nhanh từ ChromaDB và gọi LLM mặc định để kiểm tra luồng end-to-end."""
    # TODO (TV3 - G1-09): Kết nối src.ingestion.vector_store và Gemini 2.5 Flash.
    return f"[Baseline RAG] Đã nhận câu hỏi: {question}"


if __name__ == "__main__":
    sample_q = input("Nhập câu hỏi thử nghiệm: ")
    print(run_baseline(sample_q))
