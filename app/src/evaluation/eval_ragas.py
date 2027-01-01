"""Thực nghiệm Bước 2 (CLO1): Ghép top retriever với 3 LLM (Gemini, Llama 3, Mistral) chấm bằng Ragas."""

import argparse
import csv
import time
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
from datasets import Dataset
from google import genai
from groq import Groq
from huggingface_hub import InferenceClient
from ragas import evaluate
from ragas.embeddings import BaseRagasEmbeddings
from ragas.llms import BaseRagasLLM
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)
from sentence_transformers import SentenceTransformer

from src.config import get_settings
from src.rag_baseline import format_context, load_system_prompt
from src.retrieval.retrievers import SUPPORTED_METHODS, retrieve_documents

SUPPORTED_LLMS = ("gemini", "llama3", "mistral")

_GEMINI_MODELS = ("gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-2.5-flash")
_GROQ_LLAMA_MODELS = ("llama-3.3-70b-versatile", "llama-3.1-8b-instant")
_GROQ_MISTRAL_MODELS = ("mistral-saba-24b", "mixtral-8x7b-32768")
_HF_MISTRAL_MODEL = "mistralai/Mistral-7B-Instruct-v0.3"
_DEFAULT_DATASET = Path("data/golden_dataset.csv")
_DEFAULT_OUTPUT_CSV = Path("data/eval_ragas_summary.csv")
_EXPERIMENT_NAME = "PTIT-RAG-Evaluation"


def _build_prompt(question: str, context: str) -> str:
    """Ghép System Prompt v1, ngữ cảnh và câu hỏi."""
    system_prompt = load_system_prompt()
    return (
        f"{system_prompt}\n\n"
        f"### Ngữ cảnh tài liệu:\n{context}\n\n"
        f"### Câu hỏi sinh viên:\n{question}\n\n"
        "### Trả lời:"
    )


def generate_answer_with_llm(question: str, context: str, llm_name: str) -> tuple[str, float]:
    """Gọi 1 trong 3 LLM miễn phí (gemini, llama3, mistral) và trả về (answer, latency_ms)."""
    if llm_name not in SUPPORTED_LLMS:
        raise ValueError(f"Không hỗ trợ LLM '{llm_name}'. Chọn một trong: {', '.join(SUPPORTED_LLMS)}")

    settings = get_settings()
    prompt = _build_prompt(question, context)
    t0 = time.perf_counter()

    if llm_name == "gemini":
        if not settings.gemini_api_key:
            raise ValueError("Thiếu GEMINI_API_KEY trong file .env.")
        client = genai.Client(api_key=settings.gemini_api_key)
        last_err: Exception | None = None
        for model_name in _GEMINI_MODELS:
            try:
                resp = client.models.generate_content(model=model_name, contents=prompt)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                return (resp.text or "").strip(), latency_ms
            except Exception as exc:  # noqa: BLE001
                last_err = exc
        raise RuntimeError(f"Lỗi gọi Gemini: {last_err}") from last_err

    if llm_name == "llama3":
        if not settings.groq_api_key:
            raise ValueError("Thiếu GROQ_API_KEY trong file .env.")
        client = Groq(api_key=settings.groq_api_key)
        last_err = None
        for model_name in _GROQ_LLAMA_MODELS:
            try:
                resp = client.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.2,
                )
                latency_ms = (time.perf_counter() - t0) * 1000.0
                return (resp.choices[0].message.content or "").strip(), latency_ms
            except Exception as exc:  # noqa: BLE001
                last_err = exc
        raise RuntimeError(f"Lỗi gọi Groq Llama 3: {last_err}") from last_err

    # llm_name == "mistral"
    last_err = None
    if settings.groq_api_key:
        client = Groq(api_key=settings.groq_api_key)
        for model_name in _GROQ_MISTRAL_MODELS:
            try:
                resp = client.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.2,
                )
                latency_ms = (time.perf_counter() - t0) * 1000.0
                return (resp.choices[0].message.content or "").strip(), latency_ms
            except Exception as exc:  # noqa: BLE001
                last_err = exc

    if settings.hf_token:
        hf_client = InferenceClient(token=settings.hf_token)
        resp = hf_client.chat_completion(
            model=_HF_MISTRAL_MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=512,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return (resp.choices[0].message.content or "").strip(), latency_ms

    raise RuntimeError(f"Không gọi được Mistral (thiếu GROQ_API_KEY/HF_TOKEN hoặc lỗi API: {last_err})")


class _GeminiJudgeLLM(BaseRagasLLM):
    """Adapter cho phép Ragas dùng Gemini API miễn phí làm giám khảo thay cho OpenAI."""

    def __init__(self, api_key: str):
        super().__init__()
        self._client = genai.Client(api_key=api_key)

    def generate_text(self, prompt: Any, n: int = 1, temperature: float = 0.01, stop: Any = None, callbacks: Any = None):
        from langchain_core.outputs import Generation, LLMResult

        text_prompt = prompt.to_string() if hasattr(prompt, "to_string") else str(prompt)
        out = ""
        last_err: Exception | None = None
        for model_name in _GEMINI_MODELS:
            try:
                resp = self._client.models.generate_content(model=model_name, contents=text_prompt)
                out = (resp.text or "").strip()
                last_err = None
                break
            except Exception as exc:  # noqa: BLE001
                last_err = exc
        if last_err is not None and not out:
            print(f"[Cảnh báo] Ragas Gemini Judge lỗi: {last_err}")
        return LLMResult(generations=[[Generation(text=out)]])

    async def agenerate_text(
        self, prompt: Any, n: int = 1, temperature: float = 0.01, stop: Any = None, callbacks: Any = None
    ):
        return self.generate_text(prompt, n=n, temperature=temperature, stop=stop, callbacks=callbacks)

    def is_finished(self, response: Any) -> bool:
        return True


class _LocalJudgeEmbeddings(BaseRagasEmbeddings):
    """Adapter embedding cục bộ (SentenceTransformer) cho Ragas không cần OpenAI."""

    def __init__(self, model_name: str = "bkai-foundation-models/vietnamese-bi-encoder"):
        super().__init__()
        self._model = SentenceTransformer(model_name)

    def embed_query(self, text: str) -> list[float]:
        return self._model.encode([text], show_progress_bar=False)[0].tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._model.encode(texts, show_progress_bar=False).tolist()

    async def aembed_query(self, text: str) -> list[float]:
        return self.embed_query(text)

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.embed_documents(texts)


def run_ragas_scoring(samples: list[dict[str, Any]]) -> dict[str, float]:
    """Chấm 4 chỉ số Ragas (faithfulness, answer_relevancy, context_precision, context_recall)."""
    settings = get_settings()
    if not settings.gemini_api_key:
        raise ValueError("Thiếu GEMINI_API_KEY để chạy Ragas Judge LLM.")

    ds = Dataset.from_dict(
        {
            "question": [s["question"] for s in samples],
            "answer": [s["answer"] for s in samples],
            "contexts": [s["contexts"] for s in samples],
            "ground_truth": [s["ground_truth"] for s in samples],
        }
    )

    result = evaluate(
        dataset=ds,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=_GeminiJudgeLLM(api_key=settings.gemini_api_key),
        embeddings=_LocalJudgeEmbeddings(),
        raise_exceptions=False,
    )
    scores_df = result.to_pandas()
    return {
        "faithfulness": round(float(scores_df["faithfulness"].fillna(0.0).mean()), 4),
        "answer_relevancy": round(float(scores_df["answer_relevancy"].fillna(0.0).mean()), 4),
        "context_precision": round(float(scores_df["context_precision"].fillna(0.0).mean()), 4),
        "context_recall": round(float(scores_df["context_recall"].fillna(0.0).mean()), 4),
    }


def _load_dataset(dataset_path: Path, limit: int | None = None) -> list[dict[str, str]]:
    with dataset_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = [dict(row) for row in csv.DictReader(f)]
    if limit is not None and limit > 0:
        return rows[:limit]
    return rows


def evaluate_rag_matrix(
    retrievers: tuple[str, ...] = ("bge_m3",),
    llms: tuple[str, ...] = SUPPORTED_LLMS,
    top_k: int = 5,
    sleep_seconds: float = 2.0,
    dataset_path: Path | None = None,
    output_csv: Path | None = None,
    limit: int | None = None,
    log_mlflow: bool = True,
) -> pd.DataFrame:
    """Chấm 4 chỉ số Ragas + Latency cho ma trận (retriever x LLM) và log lên MLflow."""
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
    for retriever_name in retrievers:
        # Truy xuất trước 1 lần cho mỗi retriever để tiết kiệm thời gian
        retrieved_cache: list[tuple[list[dict[str, Any]], float]] = []
        for row in rows:
            t0 = time.perf_counter()
            docs = retrieve_documents(row["question"], method=retriever_name, top_k=top_k)
            ret_ms = (time.perf_counter() - t0) * 1000.0
            retrieved_cache.append((docs, ret_ms))

        for llm_name in llms:
            ragas_samples: list[dict[str, Any]] = []
            ret_latencies: list[float] = []
            llm_latencies: list[float] = []

            for row, (docs, ret_ms) in zip(rows, retrieved_cache, strict=True):
                context_str = format_context(docs)
                try:
                    answer, llm_ms = generate_answer_with_llm(row["question"], context_str, llm_name)
                except Exception as exc:  # noqa: BLE001
                    answer, llm_ms = f"[Lỗi sinh câu trả lời: {exc}]", 0.0

                ragas_samples.append(
                    {
                        "question": row["question"],
                        "answer": answer,
                        "contexts": [d["text"] for d in docs],
                        "ground_truth": row.get("ground_truth", ""),
                    }
                )
                ret_latencies.append(ret_ms)
                llm_latencies.append(llm_ms)
                if sleep_seconds > 0:
                    time.sleep(sleep_seconds)

            scores = run_ragas_scoring(ragas_samples)
            avg_ret = round(sum(ret_latencies) / len(ret_latencies), 2)
            avg_llm = round(sum(llm_latencies) / len(llm_latencies), 2)
            avg_total = round(avg_ret + avg_llm, 2)

            record = {
                "retriever": retriever_name,
                "llm": llm_name,
                "top_k": top_k,
                "num_questions": len(rows),
                **scores,
                "avg_retrieval_ms": avg_ret,
                "avg_llm_ms": avg_llm,
                "avg_total_ms": avg_total,
            }
            summary_rows.append(record)

            if log_mlflow:
                try:
                    with mlflow.start_run(run_name=f"G2-02_{retriever_name}_{llm_name}"):
                        mlflow.log_params(
                            {
                                "stage": "G2-02",
                                "retriever": retriever_name,
                                "llm": llm_name,
                                "top_k": top_k,
                                "num_questions": len(rows),
                            }
                        )
                        mlflow.log_metrics(
                            {
                                **scores,
                                "avg_retrieval_ms": avg_ret,
                                "avg_llm_ms": avg_llm,
                                "avg_total_ms": avg_total,
                            }
                        )
                except Exception as exc:  # noqa: BLE001
                    print(f"[Cảnh báo] Lỗi log MLflow cho {retriever_name}+{llm_name}: {exc}")

    df = pd.DataFrame(summary_rows).sort_values(
        by=["faithfulness", "answer_relevancy"], ascending=False
    ).reset_index(drop=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, encoding="utf-8-sig")

    if log_mlflow:
        try:
            with mlflow.start_run(run_name="G2-02_Ragas_Summary"):
                mlflow.log_artifact(str(out_path))
        except Exception as exc:  # noqa: BLE001
            print(f"[Cảnh báo] Không log được artifact tổng hợp MLflow: {exc}")

    return df


def main(argv: list[str] | None = None) -> int:
    """Điểm vào CLI cho thực nghiệm Bước 2 (G2-02)."""
    parser = argparse.ArgumentParser(description="Đánh giá 3 LLM với Ragas (G2-02).")
    parser.add_argument("--retrievers", nargs="+", default=["bge_m3"], choices=list(SUPPORTED_METHODS))
    parser.add_argument("--llms", nargs="+", default=list(SUPPORTED_LLMS), choices=list(SUPPORTED_LLMS))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--sleep", type=float, default=2.0, help="Thời gian nghỉ (giây) giữa các request.")
    parser.add_argument("--limit", type=int, default=None, help="Giới hạn số câu hỏi để chạy thử nhanh.")
    parser.add_argument("--no-mlflow", action="store_true", help="Tắt log lên MLflow.")
    args = parser.parse_args(argv)

    df = evaluate_rag_matrix(
        retrievers=tuple(args.retrievers),
        llms=tuple(args.llms),
        top_k=args.top_k,
        sleep_seconds=args.sleep,
        limit=args.limit,
        log_mlflow=not args.no_mlflow,
    )
    print("\n=== BẢNG KẾT QUẢ BƯỚC 2 (RAGAS MATRIX) ===")
    print(df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
