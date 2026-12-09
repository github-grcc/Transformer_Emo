"""Offline tests for split-preserving deduplication and the handoff bundle."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from src.data_map.freeze import VERSION, deduplicate, freeze
from src.data_map.prepare import SOURCE_FILE, SPLITS, map_rows, sha256, write_json, write_jsonl


class FreezeTests(unittest.TestCase):
    def setUp(self):
        texts = {"train": ["A", "b", "C", " c  "], "validation": [" B ", "D"], "test": ["a"]}
        self.rows = {s: map_rows([{"text": t, "label": 1} for t in texts[s]], s) for s in SPLITS}

    def test_priority_and_original_order(self):
        kept, removed = deduplicate(self.rows)
        self.assertEqual(kept, {"train": [self.rows["train"][2]],
                                "validation": self.rows["validation"], "test": self.rows["test"]})
        self.assertEqual([(r["removed_id"], r["kept_id"], r["reason"]) for r in removed],
                         [("train:0", "test:0", "cross_split"),
                          ("train:1", "validation:0", "cross_split"),
                          ("train:3", "train:2", "within_split")])

    def test_binary_conflict_stops_release(self):
        self.rows["test"][0]["label"] = 0
        with self.assertRaisesRegex(ValueError, "Conflicting binary labels"):
            deduplicate(self.rows)

    def test_reordered_input_rejected(self):
        self.rows["train"].reverse()
        with self.assertRaisesRegex(ValueError, "row order"):
            deduplicate(self.rows)

    def test_verified_reproducible_bundle(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            mapped = root / "processed" / "emotion_binary"
            for s in SPLITS:
                write_jsonl(mapped / f"{s}.jsonl", self.rows[s])
            write_json(root / "reports/data_report.json", {
                "source": json.loads(SOURCE_FILE.read_text(encoding="utf-8")),
                "processed_sha256": {s: sha256(mapped / f"{s}.jsonl") for s in SPLITS},
            })
            bundle = freeze(root)
            with ZipFile(bundle) as archive:
                manifest = json.loads(archive.read(f"{VERSION}.json"))
                self.assertEqual(manifest["remaining_duplicate_groups"], 0)
                for s in SPLITS:
                    path = root / "processed" / VERSION / f"{s}.jsonl"
                    self.assertEqual(manifest["splits"][s]["sha256"], sha256(path))
                    self.assertEqual(archive.read(path.name), path.read_bytes())
            expected = sha256(bundle)
            self.assertEqual(sha256(freeze(root)), expected)
            (mapped / "test.jsonl").write_text("", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                freeze(root)
            self.assertEqual(sha256(bundle), expected)
