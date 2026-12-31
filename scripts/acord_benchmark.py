"""Evaluate frozen ranking recipes on ACORD test judgments. No database or LLM."""
import argparse
import csv
import hashlib
import io
import json
import time
import zipfile
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from scripts.eval_retrieval import dcg

DENSE = "sentence-transformers/all-MiniLM-L6-v2"
CROSS = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DENSE_REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
CROSS_REV = "233902d25c440f23af6f7d6e94d2946bac0bee0a"


def load(path):
    with zipfile.ZipFile(path) as data:
        def read(name):
            key, = [n for n in data.namelist() if n.endswith("/" + name)]
            return data.read(key).decode("utf-8-sig")

        def rows(name):
            items = {}
            for row in map(json.loads, read(name + ".jsonl").splitlines()):
                if row["_id"] in items or not row["text"].strip():
                    raise ValueError("Duplicate key or blank text")
                items[row["_id"]] = row["text"]
            return items

        docs, queries = rows("corpus"), rows("queries")
        grades = {}
        for row in csv.DictReader(io.StringIO(read("qrels/test.tsv")), delimiter="\t"):
            q, d, g = row["query-id"], row["corpus-id"], int(row["score"])
            if q not in queries or d not in docs or g not in range(5) or d in grades.setdefault(q, {}):
                raise ValueError("Invalid judgment")
            grades[q][d] = g
        return docs, queries, grades


def bm25(docs, k=1.2, b=.75):
    words = CountVectorizer()
    counts = words.fit_transform(docs).astype(float)
    lengths = np.asarray(counts.sum(axis=1)).ravel()
    freq = (counts > 0).sum(axis=0).A1
    inv = np.log1p((len(docs) - freq + .5) / (freq + .5))
    norm = k * (1 - b + b * lengths / lengths.mean())
    counts.data *= (k + 1) / (counts.data + norm.repeat(np.diff(counts.indptr)))
    weights = counts.multiply(inv).tocsr()
    return lambda q: (weights @ words.transform([q]).T).toarray().ravel()


def quality(ids, labels):
    if len(ids) != len(set(ids)) or not set(ids) <= set(labels):
        raise ValueError("Ranking must contain unique judged candidates")
    ideal = dcg(sorted(labels.values(), reverse=True))
    if not ideal:
        raise ValueError("No positive judgment")
    best = [labels[i] for i in ids[:10]]
    return dcg(best) / ideal, sum(g > 0 for g in best) / sum(g > 0 for g in labels.values())


def benchmark(docs, queries, grades, embeddings, encode, rerank):
    """Rank only the explicitly judged candidate set of each query, using full-index IDF."""
    keys = sorted(docs)
    if len(keys) != len(embeddings) or not np.isfinite(embeddings).all():
        raise ValueError("Invalid corpus embeddings")
    texts = [docs[k] for k in keys]
    lookup = {key: i for i, key in enumerate(keys)}
    lexical = bm25(texts)
    vec = TfidfVectorizer(ngram_range=(1, 2))
    tf = vec.fit_transform(texts)
    result = []
    for qid, labels in sorted(grades.items()):
        candidates = sorted(labels)
        indices = [lookup[k] for k in candidates]
        query = queries[qid]

        def order(scores):
            if not np.isfinite(scores).all():
                raise ValueError("Nonfinite rank score")
            return np.argsort(-scores, kind="stable")

        start = time.perf_counter()
        keyword = order((tf[indices] @ vec.transform([query]).T).toarray().ravel())
        t1 = time.perf_counter()
        bm = order(lexical(query)[indices])
        t2 = time.perf_counter()
        dense = order(embeddings[indices] @ encode(query))
        t3 = time.perf_counter()
        fusion = order(1 / (61 + np.argsort(bm)) + 1 / (61 + np.argsort(dense)))
        t4 = time.perf_counter()
        subset = fusion[:20]
        scores = np.asarray(rerank([(query, docs[candidates[i]]) for i in subset])).reshape(-1)
        if len(scores) != len(subset):
            raise ValueError("Bad reranking length")
        cross = subset[order(scores)]
        t5 = time.perf_counter()
        for method, ranking, elapsed in (
            ("tfidf", keyword, t1-start), ("bm25", bm, t2-t1), ("dense", dense, t3-t2),
            ("fusion", fusion, t4-t1), ("cross_top20", cross, t5-t1)
        ):
            ids = [candidates[i] for i in ranking[:10]]
            n, recall = quality(ids, labels)
            result.append(dict(query_id=qid, method=method, nDCG10=n, recall10=recall,
                               ms=1000 * elapsed, top10=ids))
    return result


def summarize(result):
    # Paired intervals resample queries, not individual query-document pairs.
    by_name = {}
    for row in result:
        by_name.setdefault(row["method"], []).append(row)
    ref = by_name["dense"]
    boot = np.random.default_rng(42).integers(len(ref), size=(2000, len(ref)))
    table = {}
    for name, rows in by_name.items():
        assert [r["query_id"] for r in ref] == [r["query_id"] for r in rows]
        diff = np.array([a["nDCG10"] - b["nDCG10"] for a, b in zip(rows, ref)])
        table[name] = dict(ndcg10=np.mean([r["nDCG10"] for r in rows]),
                           recall10=np.mean([r["recall10"] for r in rows]),
                           p95_ms=np.percentile([r["ms"] for r in rows], 95),
                           delta_vs_dense=float(diff.mean()),
                           paired_interval=np.quantile(diff[boot].mean(axis=1), [.025, .975]).tolist())
    return table


def main():
    from sentence_transformers import CrossEncoder, SentenceTransformer
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--dense-path")
    cli.add_argument("--cross-path")
    args = cli.parse_args()
    docs, queries, grades = load(args.archive)
    enc = SentenceTransformer(args.dense_path or DENSE, revision=None if args.dense_path else DENSE_REV)
    cross = CrossEncoder(args.cross_path or CROSS, revision=None if args.cross_path else CROSS_REV,
                         max_length=256)
    def encode(text):
        return enc.encode(text, normalize_embeddings=True, show_progress_bar=False)
    def score(pairs):
        return cross.predict(pairs, batch_size=16, show_progress_bar=False)
    vectors = encode([docs[k] for k in sorted(docs)])
    score([("warmup", "example")])
    result = benchmark(docs, queries, grades, vectors, encode, score)
    output = dict(archive_sha256=hashlib.sha256(args.archive.read_bytes()).hexdigest(),
                  clauses=len(docs), queries=len(grades), judgments=sum(map(len, grades.values())),
                  dense_revision=DENSE_REV if not args.dense_path else "local",
                  cross_revision=CROSS_REV if not args.cross_path else "local",
                  systems=summarize(result), rankings=result)
    with args.output.open("x") as f:
        json.dump(output, f, indent=2, allow_nan=False)
    print(json.dumps(output["systems"], indent=2))


if __name__ == "__main__":
    main()
