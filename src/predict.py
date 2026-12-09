"""命令行推理：python -m src.predict --checkpoint artifacts/transformer_seed42.pt --text "i feel happy"
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .inference import Predictor
from .runtime import select_device


def print_result(result: dict) -> None:
    probability = result["probs"][result["label"]]
    print(f"文本: {result['text']}")
    print(f"标签: {result['label_name']} (P={probability:.4f})")
    print(
        f"概率: Negative={result['probs'][0]:.4f} "
        f"Positive={result['probs'][1]:.4f}"
    )
    if result["truncated"]:
        print("提示: 输入超过最大长度，只保留前 64 个 token")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="加载 checkpoint 做文本情感推理")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--text", action="append", help="可重复传入多条文本")
    parser.add_argument("--file", type=Path, help="每行一条文本")
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    texts = list(args.text or [])
    if args.file:
        texts.extend(
            line.strip() for line in args.file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    predictor = Predictor(args.checkpoint, select_device(args.device))
    if texts:
        for result in predictor.predict_texts(texts, args.batch_size):
            print_result(result)
    if args.interactive or not texts:
        while True:
            try:
                text = input("请输入文本（输入 exit 退出）：").strip()
            except EOFError:
                break
            if text.lower() in {"exit", "quit"}:
                break
            if not text:
                print("文本不能为空，请重新输入。")
                continue
            print_result(predictor.predict_texts([text], args.batch_size)[0])


if __name__ == "__main__":
    main()
