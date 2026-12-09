"""加载 checkpoint、批量推理和 softmax 概率输出。"""

from __future__ import annotations

from pathlib import Path

import torch

from .checkpoint import load_checkpoint
from .data_map.dataset import make_loader
from .data_map.text import LABEL_NAMES


@torch.no_grad()
def run_inference(
    model: torch.nn.Module,
    loader,
    device: torch.device,
    criterion: torch.nn.Module | None = None,
) -> tuple[dict, float | None]:
    """返回逐样本结果；整个函数不建计算图。"""
    model.eval()
    sample_ids, texts, tokens, labels, preds, probs = [], [], [], [], [], []
    loss_sum = 0.0
    total = 0
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        logits = model(input_ids, attention_mask)["logits"]
        if criterion is not None:
            loss = criterion(logits, batch["labels"].to(device))
            loss_sum += loss.item() * len(batch["labels"])
        probabilities = torch.softmax(logits, dim=-1).cpu()
        predictions = probabilities.argmax(dim=-1)
        sample_ids.extend(batch["sample_ids"])
        texts.extend(batch["texts"])
        tokens.extend(batch["tokens"])
        labels.extend(batch["labels"].tolist())
        preds.extend(predictions.tolist())
        probs.extend(probabilities.tolist())
        total += len(batch["labels"])
    result = {
        "sample_ids": sample_ids,
        "texts": texts,
        "tokens": tokens,
        "labels": labels,
        "preds": preds,
        "probs": probs,
    }
    return result, (loss_sum / total if criterion is not None else None)


class Predictor:
    """现场推理入口：词表从 checkpoint 读取，不重新建词表。"""

    def __init__(self, checkpoint_path: str | Path, device: str | torch.device = "cpu"):
        self.device = torch.device(device)
        self.model, self.preprocessor, self.checkpoint = load_checkpoint(
            checkpoint_path, self.device
        )
        self.model.eval()

    def predict_loader(self, loader) -> dict:
        predictions, _ = run_inference(self.model, loader, self.device)
        return predictions

    def predict_texts(self, texts: list[str], batch_size: int = 64) -> list[dict]:
        if not texts:
            return []
        rows = [
            {"sample_id": f"input:{index}", "text": text, "label": 0}
            for index, text in enumerate(texts)
        ]
        loader = make_loader(
            rows,
            self.preprocessor,
            batch_size=batch_size,
            shuffle=False,
            min_length=self.checkpoint["config"]["batching"]["min_length"],
        )
        predictions = self.predict_loader(loader)
        results = []
        for text, tokens, probs, pred in zip(
            texts, predictions["tokens"], predictions["probs"], predictions["preds"]
        ):
            results.append({
                "text": text,
                "tokens": tokens,
                "truncated": len(tokens) > self.preprocessor.max_length,
                "label": pred,
                "label_name": LABEL_NAMES[pred],
                "probs": probs,
            })
        return results
