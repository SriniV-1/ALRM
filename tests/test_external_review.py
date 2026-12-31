from copy import deepcopy

import numpy as np
import pytest

from scripts.acord_benchmark import benchmark, quality, summarize
from scripts.contract_review import packet, sample, metrics, reconcile, CATEGORIES


def test_rank_only_judged_with_known_gains():
    docs = {"a": "cap liability", "b": "fees monthly", "c": "liability cap"}
    queries = {"1": "cap liability"}
    vectors = np.array([[0., 1.], [1., 0.], [1., 0.]])
    rankings = benchmark(docs, queries, {"1": {"a": 4, "b": 0}}, vectors,
                         lambda q: np.array([1., 0.]),
                         lambda pairs: [int("cap" in t) for q, t in pairs])
    assert len(rankings) == 5
    assert all("c" not in r["top10"] for r in rankings)
    summary = summarize(rankings)
    assert summary["bm25"]["ndcg10"] == summary["cross_top20"]["ndcg10"] == 1
    assert summary["dense"]["ndcg10"] == pytest.approx(1 / np.log2(3))
    assert summary["dense"]["recall10"] == 1
    assert summary["fusion"]["paired_interval"][0] > 0


@pytest.mark.parametrize("ranking, labels", [(["a"], {"a": 0}), (["a", "a"], {"a": 3}),
                                             (["unknown"], {"a": 1})])
def test_bad_ranking(ranking, labels):
    with pytest.raises(ValueError):
        quality(ranking, labels)


def test_sample_is_deterministic_excludes_repeats_and_hides_metadata():
    rows = [{"title": title, "paragraphs": [{"qas": [
        {"id": title+"__audit", "answers": [{"text": "duplicate "*12}]},
        {"id": title+"__rights", "answers": [{"text": title+" independent sentences"*6}]}]}]}
            for title in ("alpha", "beta")]
    selected = sample({"data": rows}, ["DUPLICATE! "*12], 2, 1)
    assert selected == sample({"data": rows[::-1]}, ["duplicate "*12], 2, 1)
    assert {r["contract_id"] for r in selected} == {"alpha", "beta"}
    assert all("independent" in r["text"] for r in selected)
    assert all(set(v) == {"text","grades"} for v in packet(selected, "risk")["items"].values())
    with pytest.raises(ValueError):
        sample({"data": rows}, [], 3, 1)


def review(original, name, grade):
    result = deepcopy(original)
    result["reviewer"] = name
    for item in result["items"].values():
        item["grades"] = dict.fromkeys(item["grades"], grade)
    return result


def test_risk_grading_and_unsupported_category():
    blank = packet([{"contract_id":"A", "text":"example"}], "risk")
    a, b = review(blank, "Ann", "None"), review(blank, "Ben", "None")
    key = next(iter(a["items"]))
    b["items"][key]["grades"][CATEGORIES[0]] = "Low"
    pending = reconcile(blank, a, b)
    assert "grades" not in pending
    with pytest.raises(ValueError):
        reconcile(blank, a, b, review(pending, "ann", "Low"))
    result = reconcile(blank, a, b, review(pending, "C", "Low"))
    assert result["disputes"] == 1
    assert result["grades"][key][CATEGORIES[1]] == "None"
    predictions = {"study": blank["study"], "grades": {key: b["items"][key]["grades"]}}
    scores = metrics(blank, result, predictions)["categories"]
    assert scores[CATEGORIES[0]]["detection_f1"] == 1
    assert scores[CATEGORIES[1]]["detection_f1"] is None
    with pytest.raises(ValueError):
        metrics(blank, result, {**predictions, "study":"wrong"})


def test_edit_blinding_and_invalid_reviews():
    blank = packet([dict(contract_id="1", text="source", suggestion="change", model="hidden")], "edit")
    assert "hidden" not in str(blank)
    a, b = review(blank, "A", "no"), review(blank, "B", "no")
    assert reconcile(blank, a, b)["counts"]["missed_exception"] == {"no": 1}
    with pytest.raises(ValueError):
        reconcile(blank, a, a)
    bad = review(blank, "B", "unacceptable")
    with pytest.raises(ValueError):
        reconcile(blank, a, bad)
    next(iter(b["items"].values()))["suggestion"] = "different edit"
    with pytest.raises(ValueError):
        reconcile(blank, a, b)


def test_frozen_output_policy():
    from scripts.freeze_contracts import predict

    class Classifier:
        def predict_proba(self, x):
            return np.array([[.31, .2, .09, .4], [.2, .2, .1, .5]])

    data = packet([{"contract_id": "1", "text": t} for t in ["alpha", "beta"]], "risk")
    bundle = {"classifiers": dict.fromkeys(CATEGORIES, Classifier()), "identity": {"test": True}}
    frozen = predict(data, bundle, np.ones((2, 3)))
    assert [r[CATEGORIES[0]] for r in frozen["grades"].values()] == ["High", "None"]
    with pytest.raises(ValueError):
        predict(data, bundle, np.ones((1, 3)))


def test_release_guard_is_separate_from_classifier(monkeypatch):
    from backend.services import risk_analyzer as ra
    monkeypatch.setattr(ra.risk_classifier, "is_available", lambda: True)
    monkeypatch.setattr(ra.risk_classifier, "model_identity", lambda: {"probe_passed": True})
    monkeypatch.setattr(ra, "_classify_clauses_ml", lambda clauses: [])
    monkeypatch.setattr(ra.semantic_analyzer, "semantic_analyze", lambda clauses: [])
    text = "In the event of a data breach, notify the controller within 72 hours."
    assert ra.analyze_risks(text, layers=["ml"]) == []
    assert any(r["risk_type"] == "Privacy/Data Risk" and "regex" in r["sources"]
               for r in ra.analyze_risks(text))
    monkeypatch.setattr(ra.risk_classifier, "model_identity", lambda: {"probe_passed": False})
    assert ra.analyze_risks(text) == []


@pytest.mark.parametrize("threshold", [0, 0.1, 0.7, 1])
def test_fast_dedup_matches_exhaustive(threshold):
    from backend.utils.text_utils import deduplicate_risks
    import random
    rng = random.Random(5)
    examples = [{"text_snippet": " ".join(rng.choices("aabbcDEFG", k=rng.randrange(0, 10))),
                 "severity": rng.choice(["Low", "Medium", "High"])} for _ in range(125)]
    seen, expected = [], []
    for row in sorted(examples, key=lambda r: ["High", "Medium", "Low"].index(r["severity"])):
        words = set(row["text_snippet"].lower().split())
        if not any((words | other) and len(words & other) / len(words | other) >= threshold
                   for other in seen):
            expected.append(row)
            seen.append(words)
    assert deduplicate_risks(examples, threshold) == expected
