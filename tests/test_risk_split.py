"""Offline regression tests for the development holdout and calibration folds."""
import json
import unittest
from collections import Counter

import numpy as np
from sklearn.model_selection import train_test_split

from scripts.risk_report import README, REPORT, render
from scripts.risk_split import load_split, verify_partition
from scripts.train_risk_classifier import SEVERITY_CLASSES, load_dataset


class RiskSplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.spec, cls.folds = load_split()

    def test_reproduce_legacy_leak(self):
        texts, labels = load_dataset(self.rows)
        train, test = train_test_split(range(len(texts)), test_size=.2, random_state=42,
                                       stratify=labels[:, 0])
        seen = {texts[i] for i in train}
        matches = [i for i in test if texts[i] in seen]
        self.assertEqual((len(test), len(matches), len({texts[i] for i in matches})),
                         (124, 56, 47))
        self.assertEqual(Counter(self.rows[i]["source"] for i in matches),
                         {"template": 45, "negative": 9, "multi_label": 2})

    def test_all_grouped_folds(self):
        train = np.array(self.spec["train"])
        _, labels = load_dataset(self.rows)
        validations = []
        for fit, val in self.folds:
            verify_partition(self.rows, self.spec["families"], train[fit].tolist(),
                             train[val].tolist(), train)
            validations.extend(train[val])
            for column in labels[train[fit]].T:
                self.assertEqual(set(column), set(SEVERITY_CLASSES))
        self.assertCountEqual(validations, train)
        self.assertEqual(len(self.folds), 3)
        self.assertEqual(len(self.spec["test"]), 134)
        self.assertEqual(len(set(self.spec["families"])), 159)

    def test_fail_closed(self):
        rows = [{"text": "one"}, {"text": "two"}, {"text": "one"}]
        with self.assertRaisesRegex(ValueError, "Shared risk text"):
            verify_partition(rows, ["a", "b", "c"], [0, 1], [2], range(3))
        with self.assertRaisesRegex(ValueError, "Shared risk family"):
            verify_partition(rows, ["a", "a", "b"], [0, 2], [1], range(3))
        with self.assertRaisesRegex(ValueError, "indices"):
            verify_partition(rows, ["a", "b", "c"], [0, 0], [1], range(3))

    def test_public_report_tracks_holdout(self):
        result = json.loads(REPORT.read_text(encoding="utf-8"))
        self.assertIn(render(result), README.read_text(encoding="utf-8"))
        for key in ("split_id", "dataset_sha256"):
            self.assertEqual(result[key], self.spec[key])
        test = self.spec["test"]
        self.assertEqual(result["test"], len(test))
        self.assertEqual(result["test_families"], len({self.spec["families"][i] for i in test}))
        self.assertEqual(set(result["scores"]), set(self.rows[0]["labels"]))
        for cat, metrics in result["scores"].items():
            counts = Counter(self.rows[i]["labels"][cat] or "None" for i in test)
            for label in SEVERITY_CLASSES:
                self.assertEqual(metrics["report"][label]["support"], counts[label])
            self.assertEqual(metrics["detection"]["support"], len(test) - counts["None"])

    def test_refit_uses_same_support(self):
        from scripts.risk_report import MINILM
        fitted = json.loads(MINILM.read_text())
        baseline = json.loads(REPORT.read_text())
        self.assertIn("MiniLM", fitted["model"])
        for cat, metrics in fitted["scores"].items():
            for label in SEVERITY_CLASSES:
                self.assertEqual(metrics["report"][label]["support"],
                                 baseline["scores"][cat]["report"][label]["support"])
        baseline["dataset_sha256"] = "stale"
        with self.assertRaisesRegex(ValueError, "different dataset_sha256"):
            render(baseline)
