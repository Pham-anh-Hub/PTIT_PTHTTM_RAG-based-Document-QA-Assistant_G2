"""Thực nghiệm Bước 1 (CLO1): So sánh 4 phương pháp tìm kiếm trên golden_dataset.csv và log lên MLflow."""

import argparse
import csv
import time
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd

from src.config import get_settings
from src.retrieval.retrievers import SUPPORTED_METHODS, retrieve_documents

_DEFAULT_DATASET = Path("data/golden_dataset.csv")
_DEFAULT_OUTPUT_CSV = Path("data/eval_retrieval_results.csv")
_EXPERIMENT_NAME = "PTIT-RAG-Evaluation"


def _normalize_filename(name: Any) -> str:
    """Chuẩn hóa tên file về dạng basename viết thường để so khớp ổn định."""
    return Path(str(name or "").strip()).name.lower()


def _safe_int(value: Any) -> int | None:
    """Ép kiểu số trang về int an toàn."""
    try:
        return int(float(str(value).strip()))
    except (TypeError, ValueError):
        return None


def compute_retrieval_metrics(
    retrieved: list[dict[str, Any]],
    source_file: str,
    page_number: int | str,
) -> dict[str, float]:
    """Tính hit_rate, mrr và precision cho 1 câu hỏi dựa trên source_file và page_number."""
    if not retrieved:
        return {"hit_rate": 0.0, "mrr": 0.0, "precision": 0.0}

    target_file = _normalize_filename(source_file)
    target_page = _safe_int(page_number)

    hits = 0
    first_hit_rank: int | None = None
    for rank, item in enumerate(retrieved, start=1):
        meta = item.get("metadata") or {}
        src = _normalize_filename(meta.get("source") or meta.get("source_file") or meta.get("filename"))
        page = _safe_int(meta.get("page") or meta.get("page_number"))
        if src == target_file and page == target_page:
            hits += 1
            if first_hit_rank is None:
                first_hit_rank = rank

    return {
        "hit_rate": 1.0 if hits > 0 else 0.0,
        "mrr": (1.0 / first_hit_rank) if first_hit_rank is not None else 0.0,
        "precision": hits / len(retrieved),
    }


def _load_dataset(dataset_path: Path, limit: int | None = None) -> list[dict[str, str]]:
    """Đọc tập câu hỏi chuẩn từ golden_dataset.csv."""
    with dataset_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = [dict(row) for row in csv.DictReader(f)]
    if limit is not None and limit > 0:
        return rows[:limit]
    return rows


def evaluate_retrievers(
    methods: tuple[str, ...] = SUPPORTED_METHODS,
    top_ks: tuple[int, ...] = (3, 5),
    dataset_path: Path | None = None,
    output_csv: Path | None = None,
    log_mlflow: bool = True,
    limit: int | None = None,
) -> pd.DataFrame:
    """Đo Hit Rate@k, MRR@k, Precision@k và Latency của các retriever rồi log lên MLflow."""
    ds_path = dataset_path or _DEFAULT_DATASET
    out_path = output_csv or _DEFAULT_OUTPUT_CSV
    rows = _load_dataset(ds_path, limit=limit)
    if not rows:
        raise ValueError(f"Tập dữ liệu rỗng: {ds_path}")

    if log_mlflow:
        try:
            mlflow.set_tracking_uri(get_settings().mlflow_tracking_uri)
            mlflow.set_experiment(_EXPERIMENT_NAME)
        except Exception as exc:  # noqa: BLE001
            print(f"[Cảnh báo] Không kết nối được MLflow ({exc}), tiếp tục lưu CSV cục bộ.")
            log_mlflow = False

    summary_rows: list[dict[str, Any]] = []
    for method in methods:
        for top_k in top_ks:
            hit_rates: list[float] = []
            mrrs: list[float] = []
            precisions: list[float] = []
            latencies_ms: list[float] = []

            for row in rows:
                t0 = time.perf_counter()
                docs = retrieve_documents(row["question"], method=method, top_k=top_k)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                latencies_ms.append(elapsed_ms)

                metrics = compute_retrieval_metrics(
                    docs,
                    source_file=row.get("source_file", ""),
                    page_number=row.get("page_number", ""),
                )
                hit_rates.append(metrics["hit_rate"])
                mrrs.append(metrics["mrr"])
                precisions.append(metrics["precision"])

            n = len(rows)
            record = {
                "method": method,
                "top_k": top_k,
                "num_questions": n,
                "hit_rate": round(sum(hit_rates) / n, 4),
                "mrr": round(sum(mrrs) / n, 4),
                "precision": round(sum(precisions) / n, 4),
                "avg_latency_ms": round(sum(latencies_ms) / n, 2),
            }
            summary_rows.append(record)

            if log_mlflow:
                try:
                    with mlflow.start_run(run_name=f"G2-01_{method}_k{top_k}"):
                        mlflow.log_params({"stage": "G2-01", "method": method, "top_k": top_k, "num_questions": n})
                        mlflow.log_metrics(
                            {
                                "hit_rate": record["hit_rate"],
                                "mrr": record["mrr"],
                                "precision": record["precision"],
                                "avg_latency_ms": record["avg_latency_ms"],
                            }
                        )
                except Exception as exc:  # noqa: BLE001
                    print(f"[Cảnh báo] Lỗi log MLflow cho {method}@k{top_k}: {exc}")

    df = pd.DataFrame(summary_rows).sort_values(by=["hit_rate", "mrr"], ascending=False).reset_index(drop=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, encoding="utf-8-sig")

    if log_mlflow:
        try:
            with mlflow.start_run(run_name="G2-01_Retrieval_Summary"):
                mlflow.log_artifact(str(out_path))
        except Exception as exc:  # noqa: BLE001
            print(f"[Cảnh báo] Không log được artifact tổng hợp MLflow: {exc}")

    return df


def main(argv: list[str] | None = None) -> int:
    """Điểm vào CLI cho thực nghiệm Bước 1 (G2-01)."""
    parser = argparse.ArgumentParser(description="Đánh giá 4 phương pháp tìm kiếm (G2-01).")
    parser.add_argument("--methods", nargs="+", default=list(SUPPORTED_METHODS), choices=list(SUPPORTED_METHODS))
    parser.add_argument("--top-k", nargs="+", type=int, default=[3, 5])
    parser.add_argument("--limit", type=int, default=None, help="Giới hạn số câu hỏi để chạy thử nhanh.")
    parser.add_argument("--no-mlflow", action="store_true", help="Tắt log lên MLflow.")
    args = parser.parse_args(argv)

    df = evaluate_retrievers(
        methods=tuple(args.methods),
        top_ks=tuple(args.top_k),
        limit=args.limit,
        log_mlflow=not args.no_mlflow,
    )
    print("\n=== BẢNG KẾT QUẢ BƯỚC 1 (RETRIEVAL) ===")
    print(df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
