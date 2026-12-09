"""加载 checkpoint，评估指定 split 并保存指标和逐样本预测。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import torch

from .checkpoint import load_checkpoint
from .config import resolve_path
from .data_map.dataset import SPLITS, make_loader, read_split
from .data_map.text import LABEL_NAMES
from .inference import run_inference
from .metrics import classification_metrics, majority_baseline
from .models.common import parameter_counts
from .runtime import device_info, select_device, synchronize


def write_predictions(path: str | Path, predictions: dict, split: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for index, sample_id in enumerate(predictions["sample_ids"]):
            probability = predictions["probs"][index]
            truth = predictions["labels"][index]
            pred = predictions["preds"][index]
            stream.write(json.dumps({
                "sample_id": sample_id,
                "split": split,
                "text": predictions["texts"][index],
                "tokens": predictions["tokens"][index],
                "true_label": truth,
                "true_label_name": LABEL_NAMES[truth],
                "pred_label": pred,
                "pred_label_name": LABEL_NAMES[pred],
                "prob_negative": round(probability[0], 6),
                "prob_positive": round(probability[1], 6),
            }, ensure_ascii=False) + "\n")


@torch.no_grad()
def benchmark_latency(
    model: torch.nn.Module,
    loader,
    device: torch.device,
    batch_size: int,
    warmup: int = 2,
    steps: int = 10,
) -> dict:
    """只计模型前向；分词和词表编码已在 DataLoader 之前完成。"""
    batches = []
    for batch in loader:
        batches.append(batch)
        if len(batches) >= warmup + steps:
            break
    measured = batches[warmup:]
    if not measured:
        return {"measured": False}
    for batch in batches[:warmup]:
        model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
    synchronize(device)
    start = time.perf_counter()
    samples = 0
    for batch in measured:
        model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
        samples += batch["input_ids"].size(0)
    synchronize(device)
    seconds = time.perf_counter() - start
    return {
        "measured": True,
        "includes_tokenization": False,
        "model_loaded": True,
        "batch_size": batch_size,
        "warmup_batches": len(batches[:warmup]),
        "measured_batches": len(measured),
        "samples": samples,
        "ms_per_batch": round(seconds / len(measured) * 1000, 3),
        "ms_per_sample": round(seconds / samples * 1000, 3),
    }


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    split: str = "test",
    device: str = "auto",
    batch_size: int | None = None,
    output_dir: str | Path | None = None,
    data_dir: str | Path | None = None,
    benchmark: bool = True,
) -> tuple[dict, dict]:
    if split not in SPLITS:
        raise ValueError(f"split 必须是 {SPLITS}")
    device_obj = select_device(device)
    model, preprocessor, payload = load_checkpoint(checkpoint_path, device_obj)
    config = payload["config"]
    data_path = resolve_path(data_dir) if data_dir else Path(payload["data"]["processed_dir"])
    batch_size = batch_size or config["batching"]["batch_size"]

    rows = read_split(data_path / f"{split}.jsonl")
    loader = make_loader(
        rows, preprocessor, batch_size=batch_size,
        shuffle=False, min_length=config["batching"]["min_length"],
    )
    predictions, _ = run_inference(model, loader, device_obj)
    metrics = classification_metrics(predictions["labels"], predictions["preds"])
    train_labels = [row["label"] for row in read_split(data_path / "train.jsonl")]
    metrics.update({
        "checkpoint": str(Path(checkpoint_path).resolve()),
        "model": payload["model_name"],
        "seed": payload["seed"],
        "split": split,
        "count": len(predictions["labels"]),
        "majority_baseline": majority_baseline(train_labels, predictions["labels"]),
        "parameter_counts": parameter_counts(model),
        "device": device_info(device_obj),
        "inference": benchmark_latency(model, loader, device_obj, batch_size)
        if benchmark else {"measured": False},
    })

    output_dir = resolve_path(output_dir) if output_dir else (
        resolve_path(config["paths"]["results_dir"])
        / payload.get("run_name", payload["model_name"]) / f"seed{payload['seed']}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{split}_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_predictions(output_dir / f"{split}_predictions.jsonl", predictions, split)
    return metrics, predictions


def main() -> None:
    parser = argparse.ArgumentParser(description="评估已保存的模型")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=SPLITS, default="test")
    parser.add_argument("--device", default="auto", help="auto / cpu / cuda / mps")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--no-benchmark", action="store_true")
    args = parser.parse_args()

    metrics, _ = evaluate_checkpoint(
        args.checkpoint, split=args.split, device=args.device,
        batch_size=args.batch_size, output_dir=args.output_dir,
        data_dir=args.data_dir, benchmark=not args.no_benchmark,
    )
    print(f"{metrics['model']} seed={metrics['seed']} split={metrics['split']}")
    print(f"accuracy={metrics['accuracy']:.4f} macro_f1={metrics['macro_f1']:.4f}")
    for name, scores in metrics["per_class"].items():
        print(f"{name}: precision={scores['precision']:.4f} "
              f"recall={scores['recall']:.4f} f1={scores['f1']:.4f}")


if __name__ == "__main__":
    main()
