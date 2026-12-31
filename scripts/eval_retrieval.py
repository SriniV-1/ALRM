"""Make a blinded pool or score independent judgments. See docs/EVALUATION.md."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

SYSTEMS = ("keyword", "dense", "reranked")


def pool(runs):
    candidates = {}
    if not runs:
        raise ValueError("No queries")
    for query, row in runs.items():
        if not query or set(row) != set(SYSTEMS):
            raise ValueError("Require the same three systems for every query")
        ids = set()
        for run in row.values():
            ranked, ms = run["ids"], run["ms"]
            if not isinstance(ranked, list) or not all(isinstance(i, str) and i for i in ranked):
                raise ValueError("Expected an ordered list of string IDs")
            if len(set(ranked)) != len(ranked) or query in ranked:
                raise ValueError("Duplicate or self-match")
            if type(ms) not in (int, float) or not math.isfinite(ms) or ms < 0:
                raise ValueError("Expected nonnegative latency in milliseconds")
            ids.update(ranked)
        if not ids:
            raise ValueError("Empty pool")
        candidates[query] = dict.fromkeys(sorted(ids))
    return candidates


def dcg(grades):
    return sum((2 ** grade - 1) / math.log2(i + 2) for i, grade in enumerate(grades[:10]))


def score(runs, judgments):
    expected = pool(runs)
    if set(expected) != set(judgments):
        raise ValueError("Query mismatch")
    rows = {name: [] for name in SYSTEMS}
    excluded = []
    for query, ids in expected.items():
        labels = judgments[query]
        if set(ids) != set(labels) or any(type(v) is not int or v not in (0, 1, 2) for v in labels.values()):
            raise ValueError("Every pooled candidate requires an independent grade 0, 1 or 2")
        ideal = dcg(sorted(labels.values(), reverse=True))
        if not ideal:
            excluded.append(query)
            continue
        relevant = sum(v > 0 for v in labels.values())
        for name in SYSTEMS:
            grades = [labels[i] for i in runs[query][name]["ids"][:10]]
            rows[name].append((sum(v > 0 for v in grades) / relevant, dcg(grades) / ideal))
    report = {"queries": len(runs), "no_relevant_ids": excluded, "systems": {}}
    for name, values in rows.items():
        times = sorted(row[name]["ms"] for row in runs.values())
        report["systems"][name] = {
            "scored": len(values),
            "pooled_recall@10": mean(v[0] for v in values) if values else None,
            "ndcg@10": mean(v[1] for v in values) if values else None,
            "p95_ms": times[math.ceil(.95 * len(times)) - 1],
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("--judgments", type=Path, help="omit to generate the blinded form")
    args = parser.parse_args()
    runs = json.loads(args.runs.read_text())
    result = score(runs, json.loads(args.judgments.read_text())) if args.judgments else pool(runs)
    print(json.dumps(result, indent=2, allow_nan=False))
