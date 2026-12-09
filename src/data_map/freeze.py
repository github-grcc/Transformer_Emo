"""Freeze the mapped official splits as a deduplicated, offline experiment bundle."""

import argparse
from collections import Counter
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from .prepare import (ROOT, SOURCE_FILE, SPLITS, duplicate_audit, normalize_for_audit,
                      sha256, write_json, write_jsonl)

VERSION = "emotion_binary_dedup_v1"
PRIORITY = ("test", "validation", "train")


def deduplicate(mapped):
    kept = {s: [] for s in SPLITS}
    owners = {}
    removed = []
    for split in PRIORITY:
        # prepare emits original numeric row order; reject reordered or repeated IDs.
        last = -1
        for row in mapped[split]:
            sid = row["sample_id"]
            prefix, index = sid.split(":")
            if prefix != split or int(index) <= last:
                raise ValueError(f"Unexpected split or row order: {sid}")
            last = int(index)
            key = normalize_for_audit(row["text"])
            if key not in owners:
                owners[key] = (split, row)
                kept[split].append(row)
                continue
            winner_split, winner = owners[key]
            if row["label"] != winner["label"]:
                raise ValueError(f"Conflicting binary labels: {winner['sample_id']} and {sid}")
            removed.append({"removed_id": sid, "kept_id": winner["sample_id"],
                            "reason": "within_split" if split == winner_split else "cross_split"})
    return kept, removed


def freeze(root: Path):
    reports = root / "reports"
    report = json.loads((reports / "data_report.json").read_text(encoding="utf-8"))
    source = json.loads(SOURCE_FILE.read_text(encoding="utf-8"))
    if any(report["source"][k] != v for k, v in source.items()):
        raise ValueError("Mapped data does not match the pinned source")
    mapped = {}
    for s in SPLITS:
        path = root / "processed" / "emotion_binary" / f"{s}.jsonl"
        if sha256(path) != report["processed_sha256"][s]:
            raise ValueError(f"Mapped file checksum mismatch: {path}")
        with path.open(encoding="utf-8") as stream:
            mapped[s] = [json.loads(line) for line in stream]

    kept, removed = deduplicate(mapped)
    audit = duplicate_audit(kept)
    if audit["duplicate_groups"] or not all(kept.values()):
        raise ValueError("Frozen splits must be non-empty and globally unique")
    out = root / "processed" / VERSION
    stats = {}
    for s in SPLITS:
        path = out / f"{s}.jsonl"
        write_jsonl(path, kept[s])
        counts = Counter(row["label"] for row in kept[s])
        stats[s] = {"before": len(mapped[s]), "removed": len(mapped[s]) - len(kept[s]),
                    "retained": len(kept[s]), "negative": counts[0], "positive": counts[1],
                    "sha256": sha256(path)}
    manifest = {"version": VERSION, "source": source, "labels": {0: "Negative", 1: "Positive"},
                "normalization": "casefold + whitespace collapse (matching only)",
                "priority": PRIORITY, "tie_break": "lowest original row index",
                "input_sha256": report["processed_sha256"], "splits": stats,
                "remaining_duplicate_groups": audit["duplicate_groups"], "removals": removed}
    manifest_name = f"{VERSION}.json"
    write_json(reports / manifest_name, manifest)
    bundle = out.with_suffix(".zip")
    with ZipFile(bundle, "w") as archive:
        for path in [*(out / f"{s}.jsonl" for s in SPLITS), reports / manifest_name]:
            # Fixed member timestamps make the bundle reproducible on the same runtime.
            archive.writestr(ZipInfo(path.name), path.read_bytes(), compress_type=ZIP_DEFLATED)
    return bundle


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "dataset",
                        help="Dataset root previously populated by prepare")
    print(freeze(parser.parse_args().output_dir))
