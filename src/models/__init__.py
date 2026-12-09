"""模型注册与统一构建入口。"""

from __future__ import annotations

from .cnn import TextCNN
from .fc import FCClassifier
from .transformer import TransformerClassifier

MODEL_NAMES = ("fc", "cnn", "transformer")


def build_model(name: str, vocab_size: int, config: dict) -> object:
    if name == "fc":
        return FCClassifier(vocab_size, **config)
    if name == "cnn":
        return TextCNN(vocab_size, **config)
    if name == "transformer":
        return TransformerClassifier(vocab_size, **config)
    raise ValueError(f"未知模型：{name}")
