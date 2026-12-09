"""读取项目 JSON 配置，并做少量结构校验。"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "default.json"
MODEL_NAMES = ("fc", "cnn", "transformer")


def resolve_path(path: str | Path) -> Path:
    """配置中的相对路径统一相对仓库根目录解析。"""
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    config = json.loads(resolve_path(path).read_text(encoding="utf-8"))
    validate_config(config)
    return config


def validate_config(config: dict) -> None:
    """只检查会直接影响训练正确性的配置项。"""
    text = config["text"]
    batching = config["batching"]
    if batching["min_length"] < 5:
        raise ValueError("batching.min_length 不能小于 5（CNN 最大卷积核为 5）")
    if text["max_length"] < batching["min_length"]:
        raise ValueError("text.max_length 不能小于 batching.min_length")
    if text["max_vocab"] < 2 or text["min_frequency"] < 1:
        raise ValueError("词表配置不合法")
    if config["training"]["max_epochs"] < 1:
        raise ValueError("training.max_epochs 必须大于等于 1")
    for name in MODEL_NAMES:
        if name not in config["models"]:
            raise ValueError(f"缺少模型配置：{name}")
    if not config["models"]["cnn"]["kernel_sizes"]:
        raise ValueError("CNN 至少需要一个卷积核")
