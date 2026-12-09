"""分词、词表构建、编码与统计（工作流 §3.1）。

规则：小写化后按空白切分，保留标点和否定词，不做停用词/词干处理。
词表只从训练集统计；<PAD>=0，<UNK>=1。
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import cached_property
import hashlib
import json
import math
from pathlib import Path
from typing import Iterable

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
PAD_ID = 0
UNK_ID = 1
LABEL_NAMES = {0: "Negative", 1: "Positive"}
TOKENIZATION = "lowercase + whitespace split"


def tokenize(text: str, lowercase: bool = True) -> list[str]:
    """按空白分词；空文本直接报错，避免产生全 PAD 样本。"""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("文本必须是非空字符串")
    return (text.lower() if lowercase else text).split()


def count_tokens(texts: Iterable[str], lowercase: bool = True) -> Counter:
    counts = Counter()
    for text in texts:
        counts.update(tokenize(text, lowercase=lowercase))
    return counts


def build_vocab(counts: Counter, max_size: int = 10000, min_frequency: int = 1) -> list[str]:
    """按词频降序、同频字符串升序生成词表，前两个位置固定为特殊符号。"""
    candidates = [(word, freq) for word, freq in counts.items() if freq >= min_frequency]
    candidates.sort(key=lambda item: (-item[1], item[0]))
    words = [word for word, _ in candidates[: max_size - 2]]
    return [PAD_TOKEN, UNK_TOKEN, *words]


def vocab_summary(counts: Counter, tokens: list[str]) -> dict:
    """记录词表规模、训练 token 覆盖率和被截掉的低频词数量。"""
    total = sum(counts.values())
    retained = sum(counts[word] for word in tokens)
    return {
        "observed_types": len(counts),
        "observed_tokens": total,
        "vocab_size": len(tokens),
        "singleton_types": sum(1 for freq in counts.values() if freq == 1),
        "retained_token_rate": round(retained / total, 4) if total else 0.0,
    }


def _payload_sha256(payload: dict) -> str:
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class TextPreprocessor:
    """词表 + 分词/截断规则的统一入口，训练、评估和推理必须共用同一实例。"""

    tokens: tuple[str, ...]
    max_length: int = 64
    lowercase: bool = True
    min_frequency: int = 1
    max_vocab_size: int = 10000
    train_sha256: str | None = None

    def __post_init__(self):
        if self.max_length < 1:
            raise ValueError("max_length 必须大于 0")
        if tuple(self.tokens[:2]) != (PAD_TOKEN, UNK_TOKEN):
            raise ValueError("词表前两个 token 必须是 <PAD> 和 <UNK>")
        object.__setattr__(self, "tokens", tuple(self.tokens))
        if len(set(self.tokens)) != len(self.tokens):
            raise ValueError("词表中存在重复 token")

    @cached_property
    def token_to_id(self) -> dict[str, int]:
        return {token: index for index, token in enumerate(self.tokens)}

    @property
    def vocab_size(self) -> int:
        return len(self.tokens)

    def tokenize(self, text: str) -> list[str]:
        return tokenize(text, lowercase=self.lowercase)

    def encode_tokens(self, tokens: list[str]) -> list[int]:
        """只保留前 max_length 个 token；未登录词映射为 <UNK>。"""
        return [self.token_to_id.get(token, UNK_ID) for token in tokens[: self.max_length]]

    def encode(self, text: str) -> list[int]:
        return self.encode_tokens(self.tokenize(text))

    def to_dict(self) -> dict:
        payload = {
            "format_version": 1,
            "tokenization": TOKENIZATION,
            "lowercase": self.lowercase,
            "max_length": self.max_length,
            "max_vocab_size": self.max_vocab_size,
            "min_frequency": self.min_frequency,
            "pad_id": PAD_ID,
            "unk_id": UNK_ID,
            "labels": {str(label): name for label, name in LABEL_NAMES.items()},
            "train_sha256": self.train_sha256,
            "tokens": list(self.tokens),
        }
        return {**payload, "sha256": _payload_sha256(payload)}

    @classmethod
    def from_dict(cls, data: dict) -> "TextPreprocessor":
        payload = {key: value for key, value in data.items() if key != "sha256"}
        if data.get("sha256") != _payload_sha256(payload):
            raise ValueError("词表哈希不匹配，文件可能被修改")
        if data.get("tokenization") != TOKENIZATION:
            raise ValueError("分词规则与当前代码不一致")
        return cls(
            tokens=tuple(data["tokens"]),
            max_length=data["max_length"],
            lowercase=data["lowercase"],
            min_frequency=data["min_frequency"],
            max_vocab_size=data["max_vocab_size"],
            train_sha256=data.get("train_sha256"),
        )

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "TextPreprocessor":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def percentile(sorted_values: list[int], percent: float) -> int:
    """最近秩法，避免引入 numpy。"""
    index = max(0, math.ceil(percent / 100 * len(sorted_values)) - 1)
    return sorted_values[index]


def length_summary(lengths: list[int]) -> dict:
    ordered = sorted(lengths)
    return {
        "count": len(ordered),
        "mean": round(sum(ordered) / len(ordered), 2),
        "min": ordered[0],
        "max": ordered[-1],
        "p50": percentile(ordered, 50),
        "p90": percentile(ordered, 90),
        "p95": percentile(ordered, 95),
        "p99": percentile(ordered, 99),
        "le_1": sum(length <= 1 for length in ordered),
        "le_2": sum(length <= 2 for length in ordered),
        "le_3": sum(length <= 3 for length in ordered),
        "le_4": sum(length <= 4 for length in ordered),
        "le_5": sum(length <= 5 for length in ordered),
    }


def split_statistics(preprocessor: TextPreprocessor, rows: list[dict]) -> dict:
    """统计长度、UNK 和截断比例；只用于报告，不参与配置选择。"""
    lengths: list[int] = []
    token_count = 0
    unk_count = 0
    truncated = 0
    known = preprocessor.token_to_id
    for row in rows:
        tokens = preprocessor.tokenize(row["text"])
        lengths.append(len(tokens))
        token_count += len(tokens)
        unk_count += sum(token not in known for token in tokens)
        truncated += len(tokens) > preprocessor.max_length
    summary = length_summary(lengths)
    summary.update({
        "tokens": token_count,
        "unk_tokens": unk_count,
        "unk_rate": round(unk_count / token_count, 4),
        "truncated": truncated,
        "truncated_rate": round(truncated / len(rows), 4),
    })
    return summary
