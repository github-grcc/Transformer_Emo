"""训练、验证选模、checkpoint 与测试集评估入口。

示例：
    python -m src.train --model transformer
    python -m src.train --model fc --device cpu --max-epochs 1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import torch
from torch import nn

from .checkpoint import save_checkpoint
from .config import DEFAULT_CONFIG, MODEL_NAMES, load_config, resolve_path
from .data_map.dataset import dataset_info, load_splits, make_loader
from .data_map.text import (
    TextPreprocessor,
    build_vocab,
    count_tokens,
    sha256_file,
    split_statistics,
    vocab_summary,
)
from .evaluate import write_predictions
from .inference import run_inference
from .metrics import classification_metrics, majority_baseline
from .models import build_model
from .models.common import parameter_counts
from .runtime import configure_threads, device_info, select_device, set_seed


def load_or_build_vocab(
    config: dict,
    splits: dict[str, list[dict]],
    train_path: Path,
    artifacts_dir: Path,
) -> tuple[TextPreprocessor, dict]:
    """优先复用与当前训练集、当前配置匹配的词表；否则从 train 重建。"""
    text = config["text"]
    vocab_path = artifacts_dir / "vocab.json"
    train_hash = sha256_file(train_path)
    if vocab_path.exists():
        preprocessor = TextPreprocessor.load(vocab_path)
        if (
            preprocessor.train_sha256 == train_hash
            and preprocessor.max_length == text["max_length"]
            and preprocessor.max_vocab_size == text["max_vocab"]
            and preprocessor.min_frequency == text["min_frequency"]
            and preprocessor.lowercase == text["lowercase"]
        ):
            counts = count_tokens([row["text"] for row in splits["train"]], text["lowercase"])
            return preprocessor, counts

    counts = count_tokens([row["text"] for row in splits["train"]], text["lowercase"])
    tokens = build_vocab(counts, text["max_vocab"], text["min_frequency"])
    preprocessor = TextPreprocessor(
        tokens=tuple(tokens),
        max_length=text["max_length"],
        lowercase=text["lowercase"],
        min_frequency=text["min_frequency"],
        max_vocab_size=text["max_vocab"],
        train_sha256=train_hash,
    )
    preprocessor.save(vocab_path)
    return preprocessor, counts


def write_text_stats(
    path: Path,
    preprocessor: TextPreprocessor,
    splits: dict[str, list[dict]],
    counts: dict,
) -> None:
    stats = {
        "vocab": vocab_summary(counts, list(preprocessor.tokens)),
        "tokenization": preprocessor.to_dict()["tokenization"],
        "max_length": preprocessor.max_length,
        "splits": {
            split: split_statistics(preprocessor, rows) for split, rows in splits.items()
        },
    }
    path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def train_experiment(
    model_name: str,
    config: dict,
    *,
    seed: int | None = None,
    device: str | None = None,
    max_epochs: int | None = None,
    batch_size: int | None = None,
    learning_rate: float | None = None,
    num_threads: int | None = None,
    pooling: str | None = None,
    artifacts_dir: str | Path | None = None,
    results_dir: str | Path | None = None,
) -> dict:
    """训练一个模型，返回运行摘要；测试集只在选模完成后评估一次。"""
    config = json.loads(json.dumps(config))
    if pooling is not None:
        if model_name != "transformer":
            raise ValueError("池化消融只对 transformer 开放")
        config["models"]["transformer"]["pooling"] = pooling
    pooling_name = config["models"].get(model_name, {}).get("pooling")
    run_name = model_name
    if model_name == "transformer" and pooling_name not in (None, "mean"):
        run_name = f"transformer_{pooling_name}"

    seed = config["seed"] if seed is None else seed
    device = select_device(device or config["training"]["device"])
    configure_threads(
        config["training"]["num_threads"] if num_threads is None else num_threads
    )
    set_seed(seed)
    batch_size = batch_size or config["batching"]["batch_size"]
    max_epochs = max_epochs or config["training"]["max_epochs"]
    learning_rate = learning_rate or config["training"]["learning_rate"]

    # 保存实际生效的配置，而不是启动时的默认值。
    effective_config = json.loads(json.dumps(config))
    effective_config["seed"] = seed
    effective_config["batching"]["batch_size"] = batch_size
    effective_config["training"].update({
        "device": str(device),
        "max_epochs": max_epochs,
        "learning_rate": learning_rate,
        "num_threads": torch.get_num_threads(),
    })

    data_dir = resolve_path(config["data"]["processed_dir"])
    manifest = config["data"].get("manifest")
    splits = load_splits(data_dir)
    data_info = dataset_info(data_dir, resolve_path(manifest) if manifest else None)

    artifacts_dir = resolve_path(
        artifacts_dir or config["paths"]["artifacts_dir"]
    )
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    preprocessor, counts = load_or_build_vocab(
        config, splits, data_dir / "train.jsonl", artifacts_dir
    )
    write_text_stats(artifacts_dir / "text_stats.json", preprocessor, splits, counts)

    min_length = config["batching"]["min_length"]
    train_loader = make_loader(
        splits["train"], preprocessor, batch_size, shuffle=True,
        seed=seed, min_length=min_length,
    )
    validation_loader = make_loader(
        splits["validation"], preprocessor, batch_size, min_length=min_length
    )
    test_loader = make_loader(
        splits["test"], preprocessor, batch_size, min_length=min_length
    )

    # 重新播种后再建模型：同一 seed 下三个模型的 embedding 初始权重一致。
    set_seed(seed)
    model = build_model(model_name, preprocessor.vocab_size, config["models"][model_name])
    model.to(device)
    parameters = parameter_counts(model)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=config["training"]["weight_decay"],
    )
    criterion = nn.CrossEntropyLoss()

    patience = config["training"]["early_stopping_patience"]
    results_dir = resolve_path(results_dir or config["paths"]["results_dir"])
    run_dir = results_dir / run_name / f"seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = artifacts_dir / f"{run_name}_seed{seed}.pt"

    history = []
    best_f1 = -1.0
    best_epoch = 0
    best_state = None
    best_val_metrics = None
    bad_epochs = 0
    train_start = None

    for epoch in range(1, max_epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        loss_sum = 0.0
        seen = 0
        for batch in train_loader:
            if train_start is None:
                train_start = time.perf_counter()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(input_ids, attention_mask)["logits"]
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * labels.size(0)
            seen += labels.size(0)
        train_loss = loss_sum / seen

        val_predictions, val_loss = run_inference(
            model, validation_loader, device, criterion
        )
        val_metrics = classification_metrics(
            val_predictions["labels"], val_predictions["preds"]
        )
        epoch_seconds = time.perf_counter() - epoch_start
        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "epoch_seconds": round(epoch_seconds, 3),
        })
        print(
            f"epoch {epoch}/{max_epochs} train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_metrics['accuracy']:.4f} "
            f"val_macro_f1={val_metrics['macro_f1']:.4f}"
        )

        # 只保留验证 Macro-F1 最高的模型；同分保留更早的 epoch。
        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            best_val_metrics = val_metrics
            best_state = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"验证集 Macro-F1 连续 {patience} 轮未提升，提前停止")
                break

    train_seconds = time.perf_counter() - train_start
    model.load_state_dict(best_state)
    model.to(device)

    test_predictions, test_loss = run_inference(model, test_loader, device, criterion)
    test_metrics = classification_metrics(
        test_predictions["labels"], test_predictions["preds"]
    )
    test_metrics.update({
        "model": model_name,
        "seed": seed,
        "split": "test",
        "count": len(test_predictions["labels"]),
        "loss": round(test_loss, 4),
        "best_epoch": best_epoch,
        "majority_baseline": majority_baseline(
            [row["label"] for row in splits["train"]], test_predictions["labels"]
        ),
        "parameter_counts": parameters,
        "device": device_info(device),
        "data": {key: data_info[key] for key in ("version", "sha256")},
        "train_seconds": round(train_seconds, 3),
    })

    timing = {
        "train_seconds": round(train_seconds, 3),
        "scope": "首个训练 batch 至最后一轮验证结束；含逐 epoch 验证，不含 checkpoint 写盘和测试评估",
        "history": history,
    }
    checkpoint_start = time.perf_counter()
    save_checkpoint(
        checkpoint_path, model, model_name, config["models"][model_name], preprocessor,
        seed=seed, run_name=run_name, best_epoch=best_epoch,
        best_val_metrics=best_val_metrics, config=effective_config,
        data_info=data_info, device=str(device), timing=timing,
    )
    checkpoint_seconds = time.perf_counter() - checkpoint_start

    run = {
        "model": model_name,
        "run_name": run_name,
        "pooling": pooling_name,
        "seed": seed,
        "best_epoch": best_epoch,
        "config": effective_config,
        "data": data_info,
        "vocab": {
            "path": str((artifacts_dir / "vocab.json").resolve()),
            "sha256": preprocessor.to_dict()["sha256"],
            "size": preprocessor.vocab_size,
        },
        "parameters": parameters,
        "device": device_info(device),
        "timing": {**timing, "checkpoint_write_seconds": round(checkpoint_seconds, 3)},
        "best_val_metrics": best_val_metrics,
        "test_metrics": test_metrics,
        "checkpoint": str(checkpoint_path.resolve()),
    }
    (run_dir / "history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (run_dir / "run.json").write_text(
        json.dumps(run, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (run_dir / "test_metrics.json").write_text(
        json.dumps(test_metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_predictions(run_dir / "test_predictions.jsonl", test_predictions, "test")

    print(
        f"最佳 epoch={best_epoch} val_macro_f1={best_f1:.4f} "
        f"test_acc={test_metrics['accuracy']:.4f} "
        f"test_macro_f1={test_metrics['macro_f1']:.4f} "
        f"train_seconds={train_seconds:.1f}"
    )
    print(f"checkpoint: {checkpoint_path.resolve()}")
    print(f"results:    {run_dir.resolve()}")
    return run


def main() -> None:
    parser = argparse.ArgumentParser(description="训练 FC / CNN / Transformer 情感分类模型")
    parser.add_argument("--model", choices=MODEL_NAMES, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", help="auto / cpu / cuda / mps")
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--num-threads", type=int)
    parser.add_argument(
        "--pooling", choices=("mean", "max", "attention"),
        help="Transformer 池化消融：mean / max / attention",
    )
    parser.add_argument("--artifacts-dir", type=Path)
    parser.add_argument("--results-dir", type=Path)
    args = parser.parse_args()

    train_experiment(
        args.model, load_config(args.config), seed=args.seed, device=args.device,
        max_epochs=args.max_epochs, batch_size=args.batch_size,
        learning_rate=args.learning_rate, num_threads=args.num_threads,
        pooling=args.pooling,
        artifacts_dir=args.artifacts_dir, results_dir=args.results_dir,
    )


if __name__ == "__main__":
    main()
