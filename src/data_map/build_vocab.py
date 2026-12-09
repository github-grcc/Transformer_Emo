"""从训练集构建词表并输出文本统计。

示例：python -m src.data_map.build_vocab
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..config import DEFAULT_CONFIG, load_config, resolve_path
from .dataset import load_splits
from .text import (
    TextPreprocessor,
    build_vocab,
    count_tokens,
    sha256_file,
    split_statistics,
    vocab_summary,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="只从训练集构建词表")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--artifacts-dir", type=Path)
    args = parser.parse_args()

    config = load_config(args.config)
    text = config["text"]
    data_dir = resolve_path(config["data"]["processed_dir"])
    artifacts_dir = resolve_path(args.artifacts_dir or config["paths"]["artifacts_dir"])
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    splits = load_splits(data_dir)

    counts = count_tokens([row["text"] for row in splits["train"]], text["lowercase"])
    tokens = build_vocab(counts, text["max_vocab"], text["min_frequency"])
    preprocessor = TextPreprocessor(
        tokens=tuple(tokens),
        max_length=text["max_length"],
        lowercase=text["lowercase"],
        min_frequency=text["min_frequency"],
        max_vocab_size=text["max_vocab"],
        train_sha256=sha256_file(data_dir / "train.jsonl"),
    )
    preprocessor.save(artifacts_dir / "vocab.json")

    stats = {
        "vocab": vocab_summary(counts, tokens),
        "tokenization": preprocessor.to_dict()["tokenization"],
        "max_length": preprocessor.max_length,
        "splits": {
            split: split_statistics(preprocessor, rows) for split, rows in splits.items()
        },
    }
    (artifacts_dir / "text_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"词表大小: {preprocessor.vocab_size}")
    for split, summary in stats["splits"].items():
        print(
            f"{split}: P50={summary['p50']} P95={summary['p95']} "
            f"P99={summary['p99']} UNK={summary['unk_rate']:.2%} "
            f"截断={summary['truncated']}"
        )


if __name__ == "__main__":
    main()
