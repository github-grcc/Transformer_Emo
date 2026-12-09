"""生成注意力热力图：python -m src.visualize_attention --checkpoint artifacts/transformer_seed42.pt

默认从 test 选一条正类、一条负类和一条误判（或含否定词）样本。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .config import resolve_path
from .data_map.dataset import collate_batch, read_split
from .data_map.text import PAD_ID, LABEL_NAMES
from .inference import Predictor
from .runtime import select_device

NEGATION_WORDS = {"not", "no", "never", "n't", "without", "hardly", "but", "however"}


def load_predictions(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def choose_samples(rows: list[dict], sample_ids: list[str] | None, predictions: list[dict]) -> list[dict]:
    by_id = {row["sample_id"]: row for row in rows}
    if sample_ids:
        return [by_id[sample_id] for sample_id in sample_ids]

    selected: list[dict] = []
    used: set[str] = set()

    def add(row: dict | None) -> None:
        if row is not None and row["sample_id"] not in used:
            selected.append(row)
            used.add(row["sample_id"])

    add(next((row for row in rows if row["label"] == 1), None))
    add(next((row for row in rows if row["label"] == 0), None))

    for prediction in predictions:
        if prediction["true_label"] != prediction["pred_label"]:
            add(by_id.get(prediction["sample_id"]))
            break
    else:
        add(next(
            (row for row in rows if set(row["text"].lower().split()) & NEGATION_WORDS),
            None,
        ))

    for row in rows:
        if len(selected) >= 3:
            break
        add(row)
    return selected


def plot_sample(row: dict, predictor: Predictor, output_dir: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    preprocessor = predictor.preprocessor
    tokens = preprocessor.tokenize(row["text"])
    encoded = preprocessor.encode_tokens(tokens)
    item = {
        "input_ids": encoded, "label": row["label"],
        "sample_id": row["sample_id"], "tokens": tokens, "text": row["text"],
    }
    batch = collate_batch(
        [item], pad_id=PAD_ID,
        min_length=predictor.checkpoint["config"]["batching"]["min_length"],
        max_length=preprocessor.max_length,
    )
    input_ids = batch["input_ids"].to(predictor.device)
    attention_mask = batch["attention_mask"].to(predictor.device)
    with torch.no_grad():
        output = predictor.model(
            input_ids, attention_mask, return_attention=True
        )
    probabilities = torch.softmax(output["logits"], dim=-1)[0].cpu().tolist()
    prediction = int(torch.tensor(probabilities).argmax())

    truncated = len(tokens) > preprocessor.max_length
    display_tokens = tokens[: preprocessor.max_length]
    size = len(display_tokens)
    # 裁掉 PAD 行列，只保留真正送入模型的前 size 个 token
    attention = output["attention"][0, 0, :size, :size].cpu().numpy()

    height = max(4.5, min(16.0, 0.36 * size))
    width = max(6.0, min(18.0, 0.42 * size))
    figure, axis = plt.subplots(figsize=(width, height))
    maximum = float(attention.max()) or 1.0
    image = axis.imshow(attention, cmap="Blues", vmin=0.0, vmax=maximum)
    axis.set_xticks(range(size))
    axis.set_xticklabels(display_tokens, rotation=90, fontsize=max(6, 10 - size // 12))
    axis.set_yticks(range(size))
    axis.set_yticklabels(display_tokens, fontsize=max(6, 10 - size // 12))
    axis.set_xlabel("Key token")
    axis.set_ylabel("Query token")
    title = (
        f"{row['sample_id']} | true={LABEL_NAMES[row['label']]} "
        f"pred={LABEL_NAMES[prediction]} | "
        f"P(neg)={probabilities[0]:.3f}, P(pos)={probabilities[1]:.3f}"
    )
    if truncated:
        title += "\n(已截断，图中只显示前 64 个 token)"
    axis.set_title(title, fontsize=10)
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = row["sample_id"].replace(":", "_")
    image_path = output_dir / f"{stem}.png"
    figure.savefig(image_path, dpi=200)
    plt.close(figure)

    metadata = {
        "sample_id": row["sample_id"],
        "text": row["text"],
        "tokens": display_tokens,
        "truncated": truncated,
        "true_label": row["label"],
        "true_label_name": LABEL_NAMES[row["label"]],
        "pred_label": prediction,
        "pred_label_name": LABEL_NAMES[prediction],
        "probs": probabilities,
        "attention_shape": [size, size],
        "attention_before_dropout": True,
        "pad_removed": True,
        "attention": attention.tolist(),
    }
    (output_dir / f"{stem}.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return image_path


def main() -> None:
    parser = argparse.ArgumentParser(description="生成单头自注意力热力图")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation", "test"), default="test")
    parser.add_argument("--sample-ids", nargs="+")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    predictor = Predictor(args.checkpoint, select_device(args.device))
    checkpoint = predictor.checkpoint
    if checkpoint["model_name"] != "transformer":
        raise SystemExit("注意力可视化只适用于 transformer checkpoint")

    data_dir = resolve_path(args.data_dir) if args.data_dir else Path(checkpoint["data"]["processed_dir"])
    rows = read_split(data_dir / f"{args.split}.jsonl")
    config = checkpoint["config"]
    run_dir = (
        resolve_path(config["paths"]["results_dir"])
        / checkpoint["model_name"] / f"seed{checkpoint['seed']}"
    )
    predictions = load_predictions(run_dir / f"{args.split}_predictions.jsonl")
    selected = choose_samples(rows, args.sample_ids, predictions)
    if not selected:
        raise SystemExit("没有可可视化的样本")

    output_dir = resolve_path(args.output_dir) if args.output_dir else run_dir / "attention"
    for row in selected:
        path = plot_sample(row, predictor, output_dir)
        print(f"已保存: {path}")


if __name__ == "__main__":
    main()
