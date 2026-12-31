"""Build a blinded development pool from disjoint agreements, with no database."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from scripts.eval_retrieval import pool


def split(rows, held_out):
    ids, queries, index = set(), [], []
    for row in rows:
        agreement = row["contract_id"]
        key = str(row["id"])
        if not agreement or not key.strip() or row["id"] is None or not row["text"].strip() or key in ids:
            raise ValueError("Invalid or duplicate clause")
        ids.add(key)
        (queries if agreement in held_out else index).append(row)
    if not index or not queries or {r["contract_id"] for r in queries} != set(held_out):
        raise ValueError("Need distinct, known query and index agreements")
    def texts(group):
        return {" ".join(row["text"].casefold().split()) for row in group}
    if texts(queries) & texts(index):
        raise ValueError("Identical query and indexed text")
    return queries, index


def build(rows, held_out, embed, depth=10):
    queries, index = split(rows, held_out)
    if depth < 10 or len(index) < depth:
        raise ValueError("Need at least ten candidates and enough documents for the chosen depth")
    texts = [r["text"] for r in index]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    words = vectorizer.fit_transform(texts)

    def vectors(batch):
        x = np.asarray(embed(batch), dtype=float)
        if x.ndim != 2 or len(x) != len(batch) or not np.isfinite(x).all():
            raise ValueError("Invalid embeddings")
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise ValueError("Zero embedding")
        return x / norms

    dense = vectors(texts)
    ids = [str(r["id"]) for r in index]
    runs = {}
    for row in queries:
        query = [row["text"]]

        def lexical():
            return (words @ vectorizer.transform(query).T).toarray().ravel()

        def semantic():
            return dense @ vectors(query)[0]

        def rank(scores):
            return np.argsort(-scores, kind="stable")

        def fused():
            # Reciprocal rank fusion is an explicit new comparator.
            scores = np.zeros(len(index))
            for scores_for_system in (lexical(), semantic()):
                scores[rank(scores_for_system)] += 1 / (61 + np.arange(len(index)))
            return scores

        systems = {}
        for name, score in (("keyword", lexical), ("dense", semantic), ("reranked", fused)):
            start = perf_counter()
            ranked = [ids[i] for i in rank(score())[:depth]]
            systems[name] = {"ids": ranked, "ms": (perf_counter() - start) * 1000}
        runs[str(row["id"])] = systems
    return runs


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path, help="new directory outside the checkout")
    cli.add_argument("--input", type=Path, default=Path("data/eval/liability_eval.json"))
    cli.add_argument("--hold-out", nargs="+", help="query-only agreement IDs for a custom corpus")
    args = cli.parse_args()
    rows = json.loads(args.input.read_text())
    if args.hold_out:
        held_out = set(args.hold_out)
    else:
        rows = [r for r in rows if r["contract_id"].startswith("edgar_")]
        held_out = set(sorted({r["contract_id"] for r in rows})[:5])
    from backend.models.embeddings import encode
    runs = build(rows, held_out, encode)
    judgments = pool(runs)
    lookup = {str(row["id"]): row["text"] for row in rows}
    lookup = {key: lookup[key] for key in sorted(set(judgments).union(*judgments.values()))}
    args.output.mkdir(parents=True, exist_ok=False)
    for name, contents in (("runs", runs), ("blank", judgments), ("text", lookup),
                           ("query_agreements", sorted(held_out))):
        (args.output / (name + ".json")).write_text(json.dumps(contents, indent=2) + "\n")
    print(f"{len(runs)} queries from {len(held_out)} agreements, "
          f"{sum(map(len, judgments.values()))} candidate pairs awaiting review")


if __name__ == "__main__":
    main()
