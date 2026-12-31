import unittest
from scripts.eval_retrieval import pool, score


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.runs = {"q": {"keyword": {"ids": ["b"], "ms": 2},
                           "dense": {"ids": [], "ms": 4},
                           "reranked": {"ids": ["a", "b"], "ms": 7}}}

    def test_ideal_uses_entire_pool(self):
        self.assertEqual(pool(self.runs), {"q": {"a": None, "b": None}})
        s = score(self.runs, {"q": {"a": 2, "b": 1}})["systems"]
        self.assertEqual(s["keyword"]["pooled_recall@10"], .5)
        self.assertLess(s["keyword"]["ndcg@10"], .34)
        self.assertEqual(s["dense"]["ndcg@10"], 0)
        self.assertEqual(s["reranked"]["ndcg@10"], 1)

    def test_explicit_exclusions(self):
        r = score(self.runs, {"q": {"a": 0, "b": 0}})
        self.assertEqual(r["no_relevant_ids"], ["q"])
        self.assertIsNone(r["systems"]["keyword"]["ndcg@10"])

    def test_invalid_labels(self):
        for labels in ({}, {"q": {"b": 1}}, pool(self.runs), {"q": {"a": True, "b": 2}}):
            with self.assertRaises(ValueError):
                score(self.runs, labels)

    def test_invalid_runs(self):
        for ids in (["q"], ["a", "a"], "abc"):
            self.runs["q"]["dense"]["ids"] = ids
            with self.assertRaises(ValueError):
                pool(self.runs)

    def test_tenth_boundary(self):
        self.runs["q"]["keyword"]["ids"] = list("0123456789a")
        grades = dict.fromkeys(pool(self.runs)["q"], 0)
        grades["a"] = 1
        s = score(self.runs, {"q": grades})["systems"]
        self.assertEqual(s["keyword"]["pooled_recall@10"], 0)


class LiabilityTests(unittest.TestCase):
    def test_distinct_denominators(self):
        from backend.extraction.eval import evaluate_liability
        path = "data/eval/liability_eval.json"
        for cohort, count in (("edgar", 42), ("synth", 44), (None, 86)):
            result = evaluate_liability(path, [], cohort=cohort)
            self.assertEqual(result.total_examples, count)
            self.assertEqual(result.extraction_success_rate, 0)


class AgreementTests(unittest.TestCase):
    def setUp(self):
        self.rows = [{"id": i, "contract_id": f"c{i // 2}", "text": f"liability limit {i}"}
                     for i in range(16)]

    def test_group_exclusion_and_blinding(self):
        from scripts.retrieval_runs import build
        def embed(batch):
            return [[1, int(text.split()[-1])] for text in batch]
        runs = build(self.rows, {"c0"}, embed)
        self.assertEqual(set(runs), {"0", "1"})
        for pairs in pool(runs).values():
            self.assertGreaterEqual(len(pairs), 10)
            self.assertFalse({"0", "1"} & set(pairs))
            self.assertEqual(set(pairs.values()), {None})

    def test_invalid_and_duplicate_agreements(self):
        from scripts.retrieval_runs import split
        with self.assertRaises(ValueError):
            split(self.rows, {"missing"})
        self.rows[-1]["text"] = self.rows[0]["text"].upper()
        with self.assertRaisesRegex(ValueError, "Identical"):
            split(self.rows, {"c0"})
