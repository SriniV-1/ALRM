"""Offline grouped experiment, release integrity and decision-rule tests."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock
import json
import os

import numpy as np
from threadpoolctl import threadpool_limits

from backend.models.embeddings import EMBED_DIM
from backend.services import risk_classifier as runtime
from backend.services.risk_release import CATEGORIES, LABELS, load_grouped, sha256
from scripts.risk_benchmark import (
    choose_by_category, diagnostics, grouped_release, hybrid_input, read_vectors, write_vectors,
)
from scripts.risk_split import load_split
from scripts.train_risk_classifier import load_dataset, train_and_evaluate


class TestRiskBench(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.spec, cls.folds = load_split()
        cls.texts, cls.labels = load_dataset(cls.rows)
        # Synthetic unit vectors exercise the export, never a performance benchmark.
        x = np.random.default_rng(93).normal(size=(len(cls.rows), EMBED_DIM)).astype("float32")
        cls.x = x / np.linalg.norm(x, axis=1, keepdims=True)

    def test_cache_checks_digest_split_and_vectors(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            write_vectors(dest, self.x, self.spec)
            x, _ = read_vectors(dest, self.spec)
            np.testing.assert_array_equal(x, self.x)
            with self.assertRaises(ValueError):
                read_vectors(dest, dict(self.spec, dataset_sha256="stale"))
            (dest / "risk_embeddings.npy").write_bytes(b"short")
            with self.assertRaises(ValueError):
                read_vectors(dest, self.spec)
            with self.assertRaises(ValueError):
                write_vectors(dest, self.x[1:], self.spec)
            with self.assertRaises(ValueError):
                write_vectors(dest, np.zeros_like(self.x), self.spec)

    def test_selector_never_uses_outer_scores(self):
        scores = {
            "tfidf": {cat: {"cv_score": .5, "detection_f1": .1} for cat in CATEGORIES},
            "minilm": {cat: {"cv_score": .4, "detection_f1": 1} for cat in CATEGORIES},
        }
        scores["minilm"][CATEGORIES[0]]["cv_score"] = .6
        self.assertEqual(list(choose_by_category(scores).values()), ["minilm"] + ["tfidf"] * 4)

    def test_threshold_differs_from_argmax(self):
        # 0.51 total risk with a leading High class. API still withholds the risk.
        prob = np.array([[.50, .01, 0., .49], [.01, .01, .01, .97]])
        detail = diagnostics(prob, np.array(["High", "None"]), [0, 1], ["foo", "bar"])
        self.assertEqual(detail["detection_f1"], 1.0)
        self.assertEqual(detail["api_detection_f1"], 0.0)
        self.assertAlmostEqual(detail["risk_brier"], (.49**2 + .03**2) / 2)

    def test_hybrid_vocab_excludes_holdout(self):
        texts = self.texts.copy()
        for i in self.spec["test"]:
            texts[i] += " heldoutword"
        with threadpool_limits(limits=1):
            fit, _, _ = train_and_evaluate(hybrid_input(texts, self.x), self.labels,
                                           self.spec, self.folds, features="hybrid", return_models=True)
        for clf in fit.values():
            pipeline = clf.calibrated_classifiers_[0].estimator
            self.assertNotIn("heldoutword", pipeline[0].named_transformers_["lexical"].vocabulary_)

    def test_release_roundtrip_and_fail_closed(self):
        with TemporaryDirectory() as tmp, threadpool_limits(limits=1):
            dest = Path(tmp)
            dense = train_and_evaluate(self.x, self.labels, self.spec, self.folds, return_models=True)
            meta = write_vectors(dest, self.x, self.spec)
            result = grouped_release(dense, self.x, self.texts, meta, dest, verify_live=False)
            self.assertLessEqual(result["max_probability_difference"], 1e-8)
            self.assertFalse(result["live_encoder_probe"])
            path = dest / "grouped_release.json"
            raw = path.read_bytes()
            digest = result["sha256"]

            def encode(texts, normalize):
                return self.x[[self.texts[:5].index(t) for t in texts]]

            with mock.patch.dict(os.environ, ALRM_RISK_RELEASE_SHA256=digest), \
                    mock.patch.object(runtime, "_model_bundle", None), \
                    mock.patch.object(runtime, "_load_attempted", False), \
                    mock.patch.object(runtime, "RELEASE_PATH", path), \
                    mock.patch.object(runtime.emb, "encode", side_effect=encode):
                single = [runtime.classify_clause(t) for t in self.texts[:5]]
                self.assertEqual(single, runtime.classify_clauses_batch(self.texts[:5]))
                self.assertEqual(runtime.model_identity()["sha256"], digest)
            with self.assertRaisesRegex(ValueError, "hash"):
                load_grouped(raw, "bad", encode)
            with self.assertRaisesRegex(ValueError, "parity"):
                load_grouped(raw, digest, lambda rows, normalize: self.x[10:15])
            obj = json.loads(raw)
            obj["labels"] = LABELS[::-1]
            altered = json.dumps(obj).encode()
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                load_grouped(altered, sha256(altered), encode)
            with mock.patch.dict(os.environ, ALRM_RISK_RELEASE_SHA256="wrong"), \
                    mock.patch.object(runtime, "_model_bundle", None), \
                    mock.patch.object(runtime, "_load_attempted", False), \
                    mock.patch.object(runtime, "RELEASE_PATH", path), \
                    mock.patch.object(runtime.pickle, "loads") as legacy:
                self.assertIsNone(runtime.model_identity())
                self.assertFalse(runtime.is_available())
                legacy.assert_not_called()

    def test_duplicate_reweighting(self):
        probs = np.array([[.95, .03, .01, .01], [.01, .01, .01, .97]])
        test = [0, 1]
        first = diagnostics(probs, np.array(["High", "High"]), test, ["first", "second"])
        duplicated = diagnostics(probs[[0, 0, 1]], np.array(["High"] * 3),
                                 [0, 1, 2], ["first", "first", "second"])
        self.assertEqual(first["family_balanced_f1"], duplicated["family_balanced_f1"])
        self.assertGreater(duplicated["detection_f1"], first["detection_f1"])
        self.assertEqual(duplicated["positive_families"], 2)

    def test_report_tracks_release_and_split(self):
        path = runtime.RELEASE_PATH
        report = json.loads(path.with_name("comparison.json").read_bytes())
        # Public checkouts include the release identity but no private weights.
        identity = report["portable_minilm"]
        self.assertRegex(identity["sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual(identity["rows"], len(self.texts))
        self.assertLessEqual(identity["max_probability_difference"], 1e-8)
        if path.exists():
            released = json.loads(path.read_bytes())
            self.assertEqual(sha256(path.read_bytes()), identity["sha256"])
            self.assertEqual(report["vectors_sha256"], released["vectors_sha256"])
            self.assertEqual(released["probe"]["texts"], self.texts[:5])
        self.assertEqual(report["dataset_sha256"], self.spec["dataset_sha256"])
        self.assertEqual(report["api_risk_threshold"], runtime.MIN_CONFIDENCE)
        for entry in report["models"].values():
            self.assertEqual(set(entry["categories"]), set(CATEGORIES))
            for cat, detail in entry["categories"].items():
                self.assertEqual(sum(map(sum, detail["confusion"])), len(self.spec["test"]))
                self.assertTrue(set(detail["missed_risk_rows"]).issubset(self.spec["test"]))
                for field in ("detection_f1", "api_detection_f1", "family_balanced_f1"):
                    self.assertTrue(0 <= detail[field] <= 1)

    def test_optional_legal_head_uses_only_training_labels(self):
        try:
            import torch
            from safetensors.torch import load_file
        except ImportError:
            self.skipTest("Torch and safetensors are optional for cached evaluation")
        from scripts.risk_legal import fit_block

        class TinyBlock(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(5, 5)

            def forward(self, x, attention_mask):
                return (self.linear(x),)

        with TemporaryDirectory() as tmp, threadpool_limits(limits=1):
            dest = Path(tmp)
            spec = {"train": list(range(12)), "test": list(range(12, 16)),
                    "families": [str(i) for i in range(16)]}
            y = np.tile(np.array(LABELS * 4)[:, None], (1, 5))
            hidden = torch.randn(16, 1, 5)
            mask = torch.zeros(16, 1, 1, 1)

            def fit():
                torch.manual_seed(33)
                run = fit_block(TinyBlock(), hidden, mask, y, spec, 42, dest)
                model = dest / "legal_head_42.safetensors"
                self.assertEqual(run["checkpoint_sha256"], sha256(model.read_bytes()))
                return load_file(model)

            first = fit()
            y[12:] = "High"
            second = fit()
            for name, values in first.items():
                self.assertTrue(torch.equal(values, second[name]))
