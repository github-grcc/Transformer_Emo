"""checkpoint 保存与加载；推理只依赖 checkpoint 内的词表和配置。"""

from __future__ import annotations

import platform
from pathlib import Path

import torch

from .data_map.text import LABEL_NAMES, TextPreprocessor
from .models import build_model

FORMAT_VERSION = 1


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    model_name: str,
    model_config: dict,
    preprocessor: TextPreprocessor,
    *,
    seed: int,
    run_name: str | None = None,
    best_epoch: int,
    best_val_metrics: dict,
    config: dict,
    data_info: dict,
    device: str,
    timing: dict,
) -> dict:
    payload = {
        "format_version": FORMAT_VERSION,
        "model_name": model_name,
        "run_name": run_name or model_name,
        "model_config": model_config,
        "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "vocab": preprocessor.to_dict(),
        "label_names": {str(label): name for label, name in LABEL_NAMES.items()},
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_metrics": best_val_metrics,
        "config": config,
        "data": data_info,
        "device": device,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "timing": timing,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return payload


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu"):
    # checkpoint 是本项目自己生成的可信文件，因此关闭 weights_only 限制。
    payload = torch.load(path, map_location=device, weights_only=False)
    if payload.get("format_version") != FORMAT_VERSION:
        raise ValueError("checkpoint 格式版本不匹配")
    preprocessor = TextPreprocessor.from_dict(payload["vocab"])
    model = build_model(payload["model_name"], preprocessor.vocab_size, payload["model_config"])
    model.load_state_dict(payload["state_dict"])
    model.to(device).eval()
    return model, preprocessor, payload
