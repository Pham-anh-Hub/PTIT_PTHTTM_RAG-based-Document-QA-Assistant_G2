"""Quản lý và tải System Prompt từ MLflow Prompt Registry, có cơ chế fallback về file YAML local."""

from pathlib import Path

import yaml


def load_prompt(version: str = "v2") -> str:
    """Tải prompt từ MLflow nếu khả dụng; nếu không sẽ đọc file YAML trong thư mục prompts/."""
    # TODO (TV2 - G2-06): Thử tải từ MLflow Registry trước, fallback về local YAML.
    prompt_path = Path("prompts") / f"system_prompt_{version}.yaml"
    data = yaml.safe_load(prompt_path.read_text(encoding="utf-8"))
    return str(data.get("system_prompt", ""))
