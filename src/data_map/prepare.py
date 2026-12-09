"""Download the official split, remove surprise, map labels and audit results.

Run from the repository root: .venv/bin/python -m src.data_map.prepare
No tokenization, resplitting, class balancing or model training is performed.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[2]
SOURCE_FILE = Path(__file__).with_name("source.json")
SPLITS = ("train", "validation", "test")
EMOTIONS = ("sadness", "joy", "love", "anger", "fear", "surprise")
LABEL_MAP = {0: 0, 1: 1, 2: 1, 3: 0, 4: 0}
LABEL_NAMES = {0: "Negative", 1: "Positive"}
EXPECTED_COUNTS = {"train": 16000, "validation": 2000, "test": 2000}
TARGET_SHARES = {"train": 0.8, "validation": 0.1, "test": 0.1}


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize_for_audit(text: str) -> str:
    """Only for duplicate detection; exported text is NOT modified."""
    return " ".join(text.casefold().split())


def map_rows(rows: list[dict], split: str) -> list[dict]:
    mapped = []
    for index, row in enumerate(rows):
        label = row["label"]
        if type(label) is not int or label not in range(len(EMOTIONS)):
            raise ValueError(f"Unknown original label at {split}:{index}: {label!r}")
        if not isinstance(row["text"], str) or not row["text"].strip():
            raise ValueError(f"Empty or invalid text at {split}:{index}")
        # Preserve both official split membership and original row index.
        if label == 5:
            continue
        binary_label = LABEL_MAP[label]
        mapped.append({
            "sample_id": f"{split}:{index}",
            "text": row["text"],
            "label": binary_label,
            "label_name": LABEL_NAMES[binary_label],
            "original_label": label,
            "original_emotion": EMOTIONS[label],
        })
    return mapped


def duplicate_audit(mapped: dict[str, list[dict]]) -> dict:
    groups = defaultdict(list)
    for split, rows in mapped.items():
        for row in rows:
            groups[normalize_for_audit(row["text"])].append({
                "sample_id": row["sample_id"], "split": split,
                "label": row["label"], "original_label": row["original_label"],
            })
    duplicates = []
    within = Counter()
    cross_pairs = Counter()
    for text, members in groups.items():
        if len(members) < 2:
            continue
        split_counts = Counter(member["split"] for member in members)
        for split, count in split_counts.items():
            within[split] += max(0, count - 1)
        for i, first in enumerate(SPLITS):
            for second in SPLITS[i + 1:]:
                if first in split_counts and second in split_counts:
                    cross_pairs[f"{first}/{second}"] += 1
        duplicates.append({
            "normalized_text_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "cross_split": len(split_counts) > 1,
            "binary_label_conflict": len({m["label"] for m in members}) > 1,
            "original_label_conflict": len({m["original_label"] for m in members}) > 1,
            "members": members,
        })
    return {
        "normalization": "casefold + whitespace collapse; audit only",
        "policy": "report only; no automatic deduplication or relabeling",
        "duplicate_groups": len(duplicates),
        "within_split_extra_rows": {s: within[s] for s in SPLITS},
        "cross_split_groups": sum(g["cross_split"] for g in duplicates),
        "cross_split_groups_by_pair": dict(cross_pairs),
        "binary_label_conflict_groups": sum(g["binary_label_conflict"] for g in duplicates),
        "original_label_conflict_groups": sum(g["original_label_conflict"] for g in duplicates),
        "groups": duplicates,
    }


def build_report(raw: dict[str, list[dict]], mapped: dict[str, list[dict]]) -> dict:
    total = sum(len(rows) for rows in mapped.values())
    if not total or any(not mapped[s] for s in SPLITS):
        raise ValueError("Every split must remain non-empty after filtering")
    stats = {}
    checks = []

    def check(name: str, passed: bool, detail: str) -> None:
        checks.append({"name": name, "passed": passed, "detail": detail})

    train_positive = sum(r["label"] == 1 for r in mapped["train"]) / len(mapped["train"])
    for split in SPLITS:
        rows = mapped[split]
        counts = Counter(r["label"] for r in rows)
        original = Counter(r["label"] for r in raw[split])
        n = len(rows)
        share = n / total
        positive_share = counts[1] / n
        minority_share = min(counts[0], counts[1]) / n
        shift = abs(positive_share - train_positive)
        stats[split] = {
            "original_count": len(raw[split]),
            "original_emotion_counts": {name: original[i] for i, name in enumerate(EMOTIONS)},
            "removed_surprise": original[5], "retained_count": n,
            "dataset_share": share,
            "negative_count": counts[0], "positive_count": counts[1],
            "negative_share": counts[0] / n, "positive_share": positive_share,
            "majority_class_baseline_accuracy": max(counts[0], counts[1]) / n,
            "majority_minority_ratio": max(counts[0], counts[1]) / min(counts[0], counts[1])
            if min(counts[0], counts[1]) else None,
            "positive_share_shift_from_train_pp": shift * 100,
        }
        check(f"{split}: filtering count", n + original[5] == len(raw[split]), "仅删除 surprise")
        check(f"{split}: split share", abs(share - TARGET_SHARES[split]) <= 0.02,
              "与 80%/10%/10% 目标相差不超过 2 个百分点")
        check(f"{split}: class balance", minority_share >= 0.30,
              "少数类占比至少 30%（项目经验阈值，不是统计学定理）")
        check(f"{split}: class distribution shift", shift <= 0.05,
              "Positive 占比与训练集相差不超过 5 个百分点")
        if split != "train":
            check(f"{split}: evaluation support", min(counts[0], counts[1]) >= 100,
                  "评估集每类至少 100 条（课程项目初筛阈值，不保证精度置信区间）")
    duplicate_details = duplicate_audit(mapped)
    return {
        "mapping": {EMOTIONS[k]: LABEL_NAMES[v] for k, v in LABEL_MAP.items()},
        "excluded": ["surprise"], "total_retained": total,
        "split_policy": "preserve official split and row order; no balancing or resplitting",
        "splits": stats, "checks": checks,
        "distribution_checks_passed": all(c["passed"] for c in checks),
        "duplicates": {k: v for k, v in duplicate_details.items() if k != "groups"},
        "duplicate_details": duplicate_details,
    }


def render_markdown(report: dict) -> str:
    lines = [
        "# Emotion 二分类数据检查报告", "",
        f"- 数据来源：[{report['source']['repo_id']}](https://huggingface.co/datasets/{report['source']['repo_id']})，配置 `split`。",
        f"- 固定数据版本：`{report['source']['revision']}`。",
        "- 映射：sadness / anger / fear → Negative (0)；joy / love → Positive (1)；排除 surprise。",
        "- 保留官方划分和原始文本，不重划、不平衡采样、不自动去重；这是情绪标签派生的极性标注。",
        "", "## 数量与类别分布", "",
        "| 集合 | 原始 | 删除 surprise | 保留 | 占总量 | Negative | Positive | 正类占比 | 多数类基线 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for split, s in report["splits"].items():
        lines.append(f"| {split} | {s['original_count']} | {s['removed_surprise']} | "
                     f"{s['retained_count']} | {s['dataset_share']:.2%} | {s['negative_count']} | "
                     f"{s['positive_count']} | {s['positive_share']:.2%} | "
                     f"{s['majority_class_baseline_accuracy']:.2%} |")
    lines += ["", f"过滤后总量：**{report['total_retained']:,}**。", "", "## 检查结果", ""]
    for c in report["checks"]:
        lines.append(f"- {'PASS' if c['passed'] else 'WARN'} — {c['name']}：{c['detail']}。")
    lines += ["", "上述阈值用于课程项目的数据初筛，不代表样本独立性或标注准确性已经得到保证。",
              "", "## 重复与标签冲突审计", ""]
    d = report["duplicates"]
    lines += [
        "检测时仅做大小写折叠和空白归一化，导出文本不变。",
        f"- 重复文本组：{d['duplicate_groups']}。",
        f"- 集合内多余重复行：{json.dumps(d['within_split_extra_rows'], ensure_ascii=False)}。",
        f"- 跨集合重复文本组：{d['cross_split_groups']}。",
        f"- 跨集合分布：{json.dumps(d['cross_split_groups_by_pair'], ensure_ascii=False)}。",
        f"- 二分类标签冲突组：{d['binary_label_conflict_groups']}。",
        f"- 原六分类标签冲突组：{d['original_label_conflict_groups']}。",
        "- 仅报告，不擅自删除或重新标注。详细样本 ID 见 `duplicate_audit.json`。",
        "", "## 结论", "",
    ]
    if report["distribution_checks_passed"]:
        lines.append("数据量与类别比例通过本项目初筛：无需为了精确 8:1:1 重新划分，也无需强制正负类 1:1。")
    else:
        lines.append("部分分布检查未通过，请先检查 WARN 项，不自动重划或重采样。")
    if d["cross_split_groups"]:
        lines.append("存在跨集合重复；当前数据是保留官方划分的映射版，不能称为完全无泄漏的清洗版。正式实验前需确定统一去重规则，并对三个模型一致应用。")
    if d["binary_label_conflict_groups"]:
        lines.append("存在二分类标签冲突，需要人工审查；不得根据测试表现挑选标签。")
    lines += ["后续评估至少报告 Accuracy、Macro-F1 和每类 Recall；当前阶段未安装训练依赖、未训练模型。", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "dataset")
    parser.add_argument("--revision", help="Override the pinned HF revision; recorded in report")
    parser.add_argument("--offline", action="store_true", help="Rebuild using verified local raw JSONL only")
    args = parser.parse_args()
    if args.offline and args.revision:
        parser.error("--revision cannot be used with --offline")
    output = args.output_dir.resolve()
    raw_dir = output / "raw" / "emotion"
    processed_dir = output / "processed" / "emotion_binary"
    reports_dir = output / "reports"
    raw_dir.mkdir(parents=True, exist_ok=True)
    source = json.loads(SOURCE_FILE.read_text(encoding="utf-8"))

    if args.offline:
        manifest = json.loads((raw_dir / "manifest.json").read_text(encoding="utf-8"))
        if manifest["repo_id"] != source["repo_id"] or manifest["config"] != source["config"]:
            raise ValueError("Cached dataset source does not match source.json")
        if source["revision"] != "main" and manifest["revision"] != source["revision"]:
            raise ValueError("Cached revision differs from pinned source.json; download again")
        raw = {}
        for split in SPLITS:
            path = raw_dir / f"{split}.jsonl"
            if sha256(path) != manifest["raw_sha256"][split]:
                raise ValueError(f"Raw checksum mismatch: {path}")
            raw[split] = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    else:
        # Keep all download and Arrow caches inside the repository.
        os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))
        from datasets import load_dataset
        from huggingface_hub import HfApi, snapshot_download

        revision = HfApi().dataset_info(source["repo_id"], revision=args.revision or source["revision"]).sha
        snapshot = Path(snapshot_download(
            repo_id=source["repo_id"], repo_type="dataset", revision=revision,
            allow_patterns=["split/*.parquet", "README.md"],
        ))
        files = {split: sorted(str(p) for p in (snapshot / "split").glob(f"{split}-*.parquet"))
                 for split in SPLITS}
        if any(not paths for paths in files.values()):
            raise ValueError("Missing official split parquet files")
        dataset = load_dataset("parquet", data_files=files,
                               cache_dir=str(ROOT / ".cache" / "huggingface" / "datasets"))
        raw = {}
        for split in SPLITS:
            names = getattr(dataset[split].features["label"], "names", None)
            if names != list(EMOTIONS):
                raise ValueError(f"Unexpected label schema: {names!r}")
            raw[split] = [{"text": row["text"], "label": row["label"]} for row in dataset[split]]
        if {s: len(raw[s]) for s in SPLITS} != EXPECTED_COUNTS:
            raise ValueError("Unexpected source sizes; verify config/revision before continuing")
        for split in SPLITS:
            write_jsonl(raw_dir / f"{split}.jsonl", raw[split])
        shutil.copyfile(snapshot / "README.md", raw_dir / "DATASET_CARD.md")
        manifest = {
            "repo_id": source["repo_id"], "config": source["config"], "revision": revision,
            "raw_sha256": {s: sha256(raw_dir / f"{s}.jsonl") for s in SPLITS},
            "parquet_sha256": {Path(p).name: sha256(Path(p)) for paths in files.values() for p in paths},
        }
        write_json(raw_dir / "manifest.json", manifest)

    if {s: len(raw[s]) for s in SPLITS} != EXPECTED_COUNTS:
        raise ValueError("Raw data must have official 16000/2000/2000 split sizes")
    mapped = {s: map_rows(raw[s], s) for s in SPLITS}
    report = build_report(raw, mapped)
    for split in SPLITS:
        write_jsonl(processed_dir / f"{split}.jsonl", mapped[split])
    report["source"] = manifest
    report["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
    report["processed_sha256"] = {s: sha256(processed_dir / f"{s}.jsonl") for s in SPLITS}
    write_json(reports_dir / "duplicate_audit.json", report.pop("duplicate_details"))
    write_json(reports_dir / "data_report.json", report)
    (reports_dir / "data_report.md").write_text(render_markdown(report), encoding="utf-8")
    print(render_markdown(report))
    print(f"\nData: {processed_dir}\nReport: {reports_dir / 'data_report.md'}")


if __name__ == "__main__":
    main()
