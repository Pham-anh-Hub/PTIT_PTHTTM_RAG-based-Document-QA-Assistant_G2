"""Script kiểm tra kết nối các API miễn phí (Gemini, Groq, Mistral/HF) và MLflow Tracking Server (G1-07)."""

import time
from dataclasses import dataclass

import mlflow
from google import genai
from groq import Groq
from huggingface_hub import InferenceClient

from src.config import get_settings

_SMOKE_PROMPT = "Trả lời đúng 1 câu ngắn bằng tiếng Việt: Xin chào PTIT."


@dataclass
class ConnectionResult:
    """Kết quả kiểm tra một dịch vụ/mô hình kèm độ trễ và thông tin tóm tắt."""

    name: str
    ok: bool
    latency_ms: float
    detail: str


def check_gemini_chat() -> ConnectionResult:
    """Kiểm tra gọi Gemini 2.5 Flash qua Google AI Studio API."""
    settings = get_settings()
    if not settings.gemini_api_key:
        return ConnectionResult("Gemini 2.5 Flash", False, 0.0, "Thiếu GEMINI_API_KEY")

    start = time.perf_counter()
    client = genai.Client(api_key=settings.gemini_api_key)
    last_err = ""
    for model_name in ("gemini-3.5-flash", "gemini-3.1-flash-lite", "gemini-2.5-flash"):
        try:
            resp = client.models.generate_content(model=model_name, contents=_SMOKE_PROMPT)
            latency = round((time.perf_counter() - start) * 1000, 1)
            text = (resp.text or "").strip().replace("\n", " ")
            return ConnectionResult("Gemini Flash", bool(text), latency, f"{model_name}: {text[:70]}")
        except Exception as exc:  # noqa: BLE001
            last_err = str(exc)[:140]

    latency = round((time.perf_counter() - start) * 1000, 1)
    return ConnectionResult("Gemini Flash", False, latency, last_err)


def check_google_embedding() -> ConnectionResult:
    """Kiểm tra gọi Google Embedding (thử gemini-embedding-001 rồi fallback text-embedding-004)."""
    settings = get_settings()
    if not settings.gemini_api_key:
        return ConnectionResult("Google Embedding", False, 0.0, "Thiếu GEMINI_API_KEY")

    start = time.perf_counter()
    client = genai.Client(api_key=settings.gemini_api_key)
    last_err = ""
    for model_name in ("gemini-embedding-001", "text-embedding-004"):
        try:
            resp = client.models.embed_content(model=model_name, contents="Quy chế đào tạo PTIT")
            latency = round((time.perf_counter() - start) * 1000, 1)
            values = resp.embeddings[0].values if resp.embeddings else []
            return ConnectionResult(
                "Google Embedding",
                len(values) > 0,
                latency,
                f"model={model_name}, dim={len(values)}",
            )
        except Exception as exc:  # noqa: BLE001
            last_err = str(exc)[:140]

    latency = round((time.perf_counter() - start) * 1000, 1)
    return ConnectionResult("Google Embedding", False, latency, last_err)


def check_groq_llama() -> ConnectionResult:
    """Kiểm tra gọi Llama 3 miễn phí qua Groq API."""
    settings = get_settings()
    if not settings.groq_api_key:
        return ConnectionResult("Groq Llama 3", False, 0.0, "Thiếu GROQ_API_KEY")

    start = time.perf_counter()
    client = Groq(api_key=settings.groq_api_key)
    last_err = ""
    for model_name in ("qwen/qwen3.8-27b", "openai/gpt-oss-20b", "llama-3.1-8b-instant"):
        try:
            resp = client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": _SMOKE_PROMPT}],
                max_tokens=64,
            )
            latency = round((time.perf_counter() - start) * 1000, 1)
            text = (resp.choices[0].message.content or "").strip().replace("\n", " ")
            return ConnectionResult("Groq LLM", bool(text), latency, f"{model_name}: {text[:70]}")
        except Exception as exc:  # noqa: BLE001
            last_err = str(exc)[:140]

    latency = round((time.perf_counter() - start) * 1000, 1)
    return ConnectionResult("Groq LLM", False, latency, last_err)


def check_mistral() -> ConnectionResult:
    """Kiểm tra model Mistral miễn phí trên Groq hoặc HuggingFace Inference API."""
    settings = get_settings()
    if not settings.groq_api_key and not settings.hf_token:
        return ConnectionResult("Mistral", False, 0.0, "Thiếu cả GROQ_API_KEY và HF_TOKEN")

    start = time.perf_counter()
    last_err = ""

    if settings.groq_api_key:
        client = Groq(api_key=settings.groq_api_key)
        for model_name in ("mistral-saba-24b", "mixtral-8x7b-32768"):
            try:
                resp = client.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "user", "content": _SMOKE_PROMPT}],
                    max_tokens=64,
                )
                latency = round((time.perf_counter() - start) * 1000, 1)
                text = (resp.choices[0].message.content or "").strip().replace("\n", " ")
                return ConnectionResult("Mistral", bool(text), latency, f"groq/{model_name}: {text[:60]}")
            except Exception as exc:  # noqa: BLE001
                last_err = str(exc)[:140]

    if settings.hf_token:
        hf_client = InferenceClient(token=settings.hf_token)
        for model_name in (
            "mistralai/Mistral-Small-3.1-24B-Instruct-2503",
            "mistralai/NemoChonk-Nano-95B-A7B-Preview",
        ):
            try:
                resp = hf_client.chat_completion(
                    model=model_name,
                    messages=[{"role": "user", "content": _SMOKE_PROMPT}],
                    max_tokens=64,
                )
                latency = round((time.perf_counter() - start) * 1000, 1)
                text = (resp.choices[0].message.content or "").strip().replace("\n", " ")
                return ConnectionResult("Mistral", bool(text), latency, f"hf/{model_name}: {text[:60]}")
            except Exception as exc:  # noqa: BLE001
                last_err = str(exc)[:140]

    latency = round((time.perf_counter() - start) * 1000, 1)
    return ConnectionResult("Mistral", False, latency, last_err)


def check_mlflow() -> ConnectionResult:
    """Kiểm tra kết nối MLflow Tracking Server và log 1 smoke-test run vào PTIT-RAG-Evaluation."""
    settings = get_settings()
    start = time.perf_counter()
    try:
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        mlflow.set_experiment("PTIT-RAG-Evaluation")
        with mlflow.start_run(run_name="g1-07-smoke-test") as run:
            mlflow.log_param("smoke_test", True)
            mlflow.log_metric("connection_ok", 1.0)
            run_id = run.info.run_id
        latency = round((time.perf_counter() - start) * 1000, 1)
        return ConnectionResult(
            "MLflow Tracking",
            True,
            latency,
            f"experiment=PTIT-RAG-Evaluation, run_id={run_id}",
        )
    except Exception as exc:  # noqa: BLE001
        latency = round((time.perf_counter() - start) * 1000, 1)
        return ConnectionResult(
            "MLflow Tracking",
            False,
            latency,
            f"Không kết nối được {settings.mlflow_tracking_uri}: {str(exc)[:100]}",
        )


def run_all_checks() -> list[ConnectionResult]:
    """Chạy toàn bộ kiểm tra kết nối và trả về danh sách kết quả."""
    return [
        check_gemini_chat(),
        check_google_embedding(),
        check_groq_llama(),
        check_mistral(),
        check_mlflow(),
    ]


if __name__ == "__main__":
    results = run_all_checks()
    for item in results:
        tag = "[OK]" if item.ok else "[FAIL]"
        print(f"{tag:6s} {item.name:20s} | {item.latency_ms:7.1f} ms | {item.detail}")
    if not all(r.ok for r in results):
        raise SystemExit(1)
