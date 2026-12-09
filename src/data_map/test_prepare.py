"""Offline unit tests: .venv/bin/python -m unittest discover -s src/data_map -v"""

import json
import unittest

from src.data_map.prepare import ROOT, SOURCE_FILE, build_report, duplicate_audit, map_rows, normalize_for_audit


class MappingTests(unittest.TestCase):
    def test_project_root_and_pinned_source(self):
        self.assertEqual(ROOT / "src" / "data_map" / "source.json", SOURCE_FILE)
        source = json.loads(SOURCE_FILE.read_text(encoding="utf-8"))
        self.assertEqual(source["config"], "split")
        self.assertRegex(source["revision"], r"^[0-9a-f]{40}$")

    def test_mapping_and_original_indices(self):
        raw = [{"text": f"Example {label}", "label": label} for label in range(6)]
        result = map_rows(raw, "train")
        self.assertEqual([r["label"] for r in result], [0, 1, 1, 0, 0])
        self.assertEqual([r["sample_id"] for r in result], [f"train:{i}" for i in range(5)])
        self.assertEqual([r["text"] for r in result], [r["text"] for r in raw[:5]])

    def test_surprise_does_not_renumber_rows(self):
        result = map_rows([{"text": "Wow", "label": 5}, {"text": "Happy", "label": 1}], "test")
        self.assertEqual(result[0]["sample_id"], "test:1")

    def test_invalid_input_rejected(self):
        for row in ({"text": " ", "label": 0}, {"text": None, "label": 1},
                    {"text": "x", "label": 6}, {"text": "x", "label": True}):
            with self.subTest(row=row), self.assertRaises(ValueError):
                map_rows([row], "train")

    def test_text_is_preserved(self):
        text = "  I am NOT happy!\n"
        self.assertEqual(map_rows([{"text": text, "label": 0}], "train")[0]["text"], text)
        self.assertEqual(normalize_for_audit(text), "i am not happy!")

    def test_duplicate_and_conflict_audit(self):
        mapped = {
            "train": map_rows([{"text": "Hello there", "label": 1},
                               {"text": "HELLO  there", "label": 2}], "train"),
            "validation": map_rows([{"text": "hello there", "label": 0}], "validation"),
            "test": map_rows([{"text": "unique", "label": 3}], "test"),
        }
        audit = duplicate_audit(mapped)
        self.assertEqual(audit["duplicate_groups"], 1)
        self.assertEqual(audit["within_split_extra_rows"]["train"], 1)
        self.assertEqual(audit["cross_split_groups_by_pair"], {"train/validation": 1})
        self.assertEqual(audit["binary_label_conflict_groups"], 1)

    def test_balanced_distributions_pass(self):
        raw = {split: [{"text": f"{split}-{i}", "label": i % 2} for i in range(n)]
               for split, n in (("train", 1600), ("validation", 200), ("test", 200))}
        mapped = {s: map_rows(rows, s) for s, rows in raw.items()}
        report = build_report(raw, mapped)
        self.assertTrue(report["distribution_checks_passed"])
        self.assertEqual(report["total_retained"], 2000)
        self.assertEqual(report["splits"]["train"]["dataset_share"], 0.8)

    def test_single_class_flags_warning_without_division_error(self):
        raw = {s: [{"text": s, "label": 0}] for s in ("train", "validation", "test")}
        report = build_report(raw, {s: map_rows(rows, s) for s, rows in raw.items()})
        self.assertFalse(report["distribution_checks_passed"])
        self.assertIsNone(report["splits"]["train"]["majority_minority_ratio"])

    def test_empty_filtered_split_rejected(self):
        raw = {s: [{"text": "wow", "label": 5}] for s in ("train", "validation", "test")}
        with self.assertRaises(ValueError):
            build_report(raw, {s: map_rows(rows, s) for s, rows in raw.items()})


if __name__ == "__main__":
    unittest.main()
