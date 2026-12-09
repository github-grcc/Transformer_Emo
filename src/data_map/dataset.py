"""JSONL 数据集、动态 padding 和 DataLoader（工作流 §3.2）。"""

from __future__ import annotations

from functools import partial
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from .text import PAD_ID, TextPreprocessor, sha256_file

SPLITS = ("train", "validation", "test")


def read_split(path: str | Path) -> list[dict]:
    """读取一个 split，只检查模型真正依赖的字段。"""
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if not isinstance(row.get("text"), str) or not row["text"].strip():
                raise ValueError(f"空文本或 text 字段缺失：{path}")
            if type(row.get("label")) is not int or row["label"] not in (0, 1):
                raise ValueError(f"标签必须是 0 或 1：{path}")
            rows.append(row)
    if not rows:
        raise ValueError(f"空数据文件：{path}")
    return rows


def load_splits(data_dir: str | Path) -> dict[str, list[dict]]:
    return {split: read_split(Path(data_dir) / f"{split}.jsonl") for split in SPLITS}


def dataset_info(data_dir: str | Path, manifest_path: str | Path | None = None) -> dict:
    """返回数据版本和三个文件哈希；有清单时顺便校验。"""
    data_dir = Path(data_dir)
    hashes = {split: sha256_file(data_dir / f"{split}.jsonl") for split in SPLITS}
    version = data_dir.name
    if manifest_path and Path(manifest_path).exists():
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        for split in SPLITS:
            if hashes[split] != manifest["splits"][split]["sha256"]:
                raise ValueError(f"{split}.jsonl 与冻结清单哈希不一致")
        version = manifest.get("version", version)
    return {"version": version, "processed_dir": str(data_dir.resolve()), "sha256": hashes}


class EmotionDataset(Dataset):
    """提前分词并缓存，训练每个 epoch 不重复做文本处理。"""

    def __init__(self, rows: list[dict], preprocessor: TextPreprocessor):
        self.preprocessor = preprocessor
        self.items = []
        for row in rows:
            tokens = preprocessor.tokenize(row["text"])
            self.items.append({
                "input_ids": preprocessor.encode_tokens(tokens),
                "label": row["label"],
                "sample_id": row["sample_id"],
                "tokens": tokens,
                "text": row["text"],
            })

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict:
        return self.items[index]


def collate_batch(
    items: list[dict],
    pad_id: int = PAD_ID,
    min_length: int = 5,
    max_length: int = 64,
) -> dict:
    """右侧补齐到 max(本批最长, 5)，并生成 True=真实 token 的 mask。"""
    length = max(max(len(item["input_ids"]) for item in items), min_length)
    if length > max_length:
        raise ValueError(f"批长度 {length} 超过 max_length={max_length}")
    input_ids = torch.full((len(items), length), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(items), length), dtype=torch.bool)
    for row, item in enumerate(items):
        size = len(item["input_ids"])
        input_ids[row, :size] = torch.tensor(item["input_ids"], dtype=torch.long)
        attention_mask[row, :size] = True
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": torch.tensor([item["label"] for item in items], dtype=torch.long),
        "sample_ids": [item["sample_id"] for item in items],
        "tokens": [item["tokens"] for item in items],
        "texts": [item["text"] for item in items],
    }


def make_loader(
    rows: list[dict],
    preprocessor: TextPreprocessor,
    batch_size: int = 64,
    shuffle: bool = False,
    seed: int = 0,
    min_length: int = 5,
    num_workers: int = 0,
) -> DataLoader:
    """训练集用独立生成器打乱，验证/测试保持原顺序且不丢尾部 batch。"""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        EmotionDataset(rows, preprocessor),
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator if shuffle else None,
        num_workers=num_workers,
        drop_last=False,
        collate_fn=partial(
            collate_batch,
            pad_id=PAD_ID,
            min_length=min_length,
            max_length=preprocessor.max_length,
        ),
    )
