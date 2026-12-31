"""Build a portable, blinded review form and reconcile two independent exports."""
import argparse
import hashlib
import json
from pathlib import Path
import random

from scripts.eval_retrieval import pool, score


def read(path):
    return path.read_text(encoding="utf-8")


def prepare(root):
    runs = json.loads(read(root / "runs.json"))
    expected = pool(runs)
    texts = json.loads(read(root / "text.json"))
    ids = set(expected).union(*expected.values())
    if set(texts) != ids or any(not isinstance(t, str) or not t.strip() for t in texts.values()):
        raise ValueError("Missing or unexpected clause text")
    payload = json.dumps([expected, texts], sort_keys=True, ensure_ascii=False)
    version = hashlib.sha256(payload.encode()).hexdigest()
    # Exclude model identity, ranking, timing and source IDs from the review form.
    rng = random.Random(version)
    pairs = []
    for query in sorted(expected):
        docs = sorted(expected[query])
        rng.shuffle(docs)
        pairs.extend((query, doc) for doc in docs)
    # Bind numeric grades to their exact order across Python versions.
    version = hashlib.sha256(json.dumps([version, pairs]).encode()).hexdigest()
    return runs, texts, version, pairs


def form(texts, version, pairs, subset=None):
    chosen = list(range(len(pairs))) if subset is None else subset
    if not chosen:
        raise ValueError("No review pairs")
    keys = sorted({key for i in chosen for key in pairs[i]})
    indices = {k: i for i, k in enumerate(keys)}
    data = {"version": version, "texts": [texts[k] for k in keys],
            "items": [[i, indices[pairs[i][0]], indices[pairs[i][1]]] for i in chosen]}
    serialized = json.dumps(data, ensure_ascii=True).replace("<", r"\u003c")
    return read(Path(__file__).with_name("review_template.html")).replace("__PACKET__", serialized)


def grades(export, version, wanted):
    if not isinstance(export, dict) or export.get("version") != version:
        raise ValueError("Different review packet")
    labels = export.get("grades")
    if not isinstance(labels, dict) or set(labels) != {str(i) for i in wanted}:
        raise ValueError("Missing or extra judgments")
    if any(type(v) is not int or v not in (0, 1, 2) for v in labels.values()):
        raise ValueError("Finish all grades with 0, 1 or 2")
    return {int(i): v for i, v in labels.items()}


def reconcile(packet, first, second, resolution=None):
    runs, texts, version, pairs = packet
    a, b = [grades(x, version, range(len(pairs))) for x in (first, second)]
    disputed = [i for i in range(len(pairs)) if a[i] != b[i]]
    report = {"version": version, "pairs": len(pairs), "disputes": len(disputed),
              "agreement": 1 - len(disputed) / len(pairs)}
    if disputed and resolution is None:
        return report, form(texts, version, pairs, disputed)
    if resolution is not None:
        a.update(grades(resolution, version, disputed))
    labels = pool(runs)
    for i, (query, doc) in enumerate(pairs):
        labels[query][doc] = a[i]
    report.update(judgments=labels, metrics=score(runs, labels))
    return report, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("output", type=Path, help="New file for the HTML form or final JSON report")
    parser.add_argument("--reviews", nargs=2, type=Path)
    parser.add_argument("--resolution", type=Path)
    args = parser.parse_args()
    if args.resolution and not args.reviews:
        parser.error("--resolution needs both original reviews")
    packet = prepare(args.pilot)
    if not args.reviews:
        result = form(*packet[1:])
        suffix = ".html"
    else:
        if args.reviews[0].samefile(args.reviews[1]):
            parser.error("Supply two different reviewer files")
        report, page = reconcile(packet, *(json.loads(read(p)) for p in args.reviews),
                                 json.loads(read(args.resolution)) if args.resolution else None)
        print(f"{report['disputes']} disputes across {report['pairs']} pairs")
        result = page or json.dumps(report, indent=2, allow_nan=False)
        suffix = ".html" if page else ".json"
    destination = args.output.with_suffix(suffix)
    with destination.open("x", encoding="utf-8") as f:
        f.write(result)
    print(destination)


if __name__ == "__main__":
    main()
