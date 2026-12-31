import json
from pathlib import Path
import tempfile
import unittest

from scripts.review_packet import form, prepare, reconcile


class ReviewTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        runs = {"secret_query": {
            "keyword": {"ids": ["secret_b"], "ms": 9005.678},
            "dense": {"ids": [], "ms": 4},
            "reranked": {"ids": ["secret_a", "secret_b"], "ms": 5},
        }}
        self.texts = {"secret_query": "What is covered?", "secret_a": "Loss </script> limit",
                      "secret_b": "Miscellaneous"}
        (self.root / "runs.json").write_text(json.dumps(runs))
        self.write_texts()
        self.packet = prepare(self.root)
        _, _, self.version, self.pairs = self.packet
        self.a = str(self.pairs.index(("secret_query", "secret_a")))
        self.b = str(self.pairs.index(("secret_query", "secret_b")))
        self.first = self.export({self.a: 2, self.b: 1})
        self.second = self.export({self.a: 0, self.b: 1})

    def write_texts(self):
        (self.root / "text.json").write_text(json.dumps(self.texts))

    def export(self, labels):
        return {"version": self.version, "grades": labels}

    def test_blind_stable_and_escaped(self):
        page = form(*self.packet[1:])
        self.assertEqual(page, form(*prepare(self.root)[1:]))
        for hidden in ("secret_", "keyword", "reranked", "9005.678", "Loss </script>"):
            self.assertNotIn(hidden, page)
        self.assertIn(r"Loss \u003c/script> limit", page)

    def test_changed_text_invalidates_labels(self):
        self.texts["secret_a"] = "Revised"
        self.write_texts()
        with self.assertRaisesRegex(ValueError, "Different review"):
            reconcile(prepare(self.root), self.first, self.second)
        del self.texts["secret_a"]
        self.write_texts()
        with self.assertRaisesRegex(ValueError, "clause text"):
            prepare(self.root)

    def test_invalid_review(self):
        for invalid in (None, [], {}, self.export({}), self.export({"9": 1, self.b: 2}),
                        *(self.export({self.a: i, self.b: 1}) for i in (None, True, "0", -1, 3, 2.0))):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                reconcile(self.packet, self.first, invalid)

    def test_agreement(self):
        report, page = reconcile(self.packet, self.first, self.first)
        self.assertIsNone(page)
        self.assertEqual(report["agreement"], 1)
        systems = report["metrics"]["systems"]
        self.assertEqual(systems["keyword"]["pooled_recall@10"], .5)
        self.assertEqual(systems["reranked"]["ndcg@10"], 1)

    def test_blind_disputes_before_scoring(self):
        report, page = reconcile(self.packet, self.first, self.second)
        self.assertEqual(report["agreement"], .5)
        self.assertNotIn("metrics", report)
        self.assertNotIn("judgments", report)
        self.assertIn("Loss", page)
        self.assertNotIn("Miscellaneous", page)
        for wrong in (self.first, self.export({}), self.export({self.b: 0})):
            with self.assertRaises(ValueError):
                reconcile(self.packet, self.first, self.second, wrong)
        resolved, page = reconcile(self.packet, self.first, self.second, self.export({self.a: 0}))
        self.assertIsNone(page)
        self.assertEqual(resolved["disputes"], 1)
        self.assertEqual(resolved["judgments"]["secret_query"], {"secret_a": 0, "secret_b": 1})
        self.assertEqual(resolved["metrics"]["systems"]["keyword"]["pooled_recall@10"], 1)
