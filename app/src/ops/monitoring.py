"""Ghi log giám sát mọi lượt hỏi-đáp (câu hỏi, nguồn trích dẫn, độ trễ retrieval/LLM, trạng thái) ra JSONL & MLflow."""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any


def log_interaction(record: dict[str, Any], log_file: Path = Path("monitoring_logs.jsonl")) -> None:
    """Ghi một bản ghi JSONL phục vụ theo dõi độ trễ và kiểm tra chất lượng trả lời."""
    payload = {"timestamp": datetime.now(timezone.utc).isoformat(), **record}
    with log_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")
