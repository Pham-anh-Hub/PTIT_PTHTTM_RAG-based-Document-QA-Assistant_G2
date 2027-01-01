"""Script CLI đánh giá tự động (Regression Evaluation - G3-03) khi thay đổi Prompt hoặc dữ liệu."""

import argparse


def main() -> None:
    """Nhận tham số dòng lệnh (--sample-size, --prompt-version) và chạy chấm điểm Ragas."""
    parser = argparse.ArgumentParser(description="Chạy đánh giá tự động hệ thống RAG")
    parser.add_argument("--sample-size", type=int, default=5, help="Số câu hỏi mẫu từ golden_dataset.csv")
    parser.add_argument("--prompt-version", type=str, default="v2", help="Phiên bản prompt cần đánh giá")
    args = parser.parse_args()
    print(f"Chuẩn bị chạy eval với sample_size={args.sample_size}, prompt_version={args.prompt_version}")
    # TODO (TV2 - G3-03): Gọi pipeline đánh giá và đẩy kết quả lên MLflow.


if __name__ == "__main__":
    main()
