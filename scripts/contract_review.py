"""Prepare a blinded external risk or redline study, reconcile and score offline."""
import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

from backend.services.risk_release import CATEGORIES, LABELS

EDIT = ["missed_exception", "changed_obligation", "unsupported_suggestion"]
ROOT = Path(__file__).resolve().parents[1]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def normalize(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def sample(cuad, excluded, count=100, each=5):
    """Deterministic candidate set, independent of model outputs. CUAD topic tags stay hidden."""
    blocked = {normalize(text) for text in excluded}
    docs = sorted(cuad["data"], key=lambda x: digest(x["title"]))
    found, saved = set(), []
    for doc in docs:
        title = doc["title"]
        if title in found:
            raise ValueError("Duplicate contract")
        found.add(title)
        candidates = {}
        for para in doc["paragraphs"]:
            for question in para["qas"]:
                tag = question["id"].rsplit("__", 1)[1]
                if tag in {"Document Name", "Parties", "Agreement Date", "Effective Date", "Expiration Date"}:
                    continue
                for answer in question["answers"]:
                    text = " ".join(answer["text"].split())
                    if 80 <= len(text) <= 1800 and normalize(text) not in blocked:
                        candidates.setdefault(tag, set()).add(text)
        selected, seen = [], set()
        for tag in sorted(candidates, key=lambda t: digest([title, t])):
            for text in sorted(candidates[tag], key=digest):
                if normalize(text) in seen:
                    continue
                selected.append(dict(contract_id=title, topic=tag, text=text))
                seen.add(normalize(text))
                break
            if len(selected) == each:
                saved.extend(selected)
                blocked.update(seen)
                break
        if len(saved) == count * each:
            return saved
    raise ValueError("Insufficient distinct contracts or clauses")


def packet(rows, mode):
    if mode not in ("risk", "edit") or not rows:
        raise ValueError("Invalid study")
    if any(not r["contract_id"].strip() or not r["text"].strip() for r in rows):
        raise ValueError("Missing source or text")
    if mode == "edit" and any(not r["suggestion"].strip() for r in rows):
        raise ValueError("Missing proposed edit")
    items = {}
    for r in rows:
        visible = {k: r[k] for k in (["text"] if mode == "risk" else ["text", "suggestion"])}
        key = digest(visible)[:24]
        if key in items:
            raise ValueError("Repeated review item")
        items[key] = visible
    fields = CATEGORIES if mode == "risk" else EDIT
    choices = LABELS if mode == "risk" else ["yes", "no"]
    study = digest([rows, mode, fields, choices])
    keys = sorted(items)
    random.Random(study).shuffle(keys)
    return dict(study=study, mode=mode, reviewer="", allowed=choices,
                items={k: dict(**items[k], grades=dict.fromkeys(fields)) for k in keys})


def validate(original, review, keys):
    name = review.get("reviewer")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Reviewer ID required")
    if review.get("study") != original["study"] or set(review["items"]) != set(keys):
        raise ValueError("Wrong study or incomplete review")
    for k in keys:
        row = review["items"][k]
        expected = original["items"][k]
        if row.keys() != expected.keys() or any(row[a] != expected[a] for a in expected if a != "grades"):
            raise ValueError("Edited text")
        if (row["grades"].keys() != expected["grades"].keys()
                or any(v not in original["allowed"] for v in row["grades"].values())):
            raise ValueError("Invalid or missing grade")
    return name.strip().casefold()


def reconcile(original, first, second, resolution=None):
    keys = list(original["items"])
    ids = {validate(original, r, keys) for r in (first, second)}
    if len(ids) != 2:
        raise ValueError("Use different reviewer IDs")
    a, b = first["items"], second["items"]
    fields = list(a[keys[0]]["grades"])
    disputes = [k for k in keys if a[k]["grades"] != b[k]["grades"]]
    if disputes and resolution is None:
        return {**original, "items": {k: original["items"][k] for k in disputes}}
    if resolution is not None and validate(original, resolution, disputes) in ids:
        raise ValueError("Require a third reviewer")
    final = {k: a[k]["grades"].copy() for k in keys}
    for k in disputes:
        for field in fields:
            if a[k]["grades"][field] != b[k]["grades"][field]:
                final[k][field] = resolution["items"][k]["grades"][field]
    agreement = {f: sum(a[k]["grades"][f] == b[k]["grades"][f] for k in keys)/len(keys) for f in fields}
    return dict(study=original["study"], mode=original["mode"], items_reviewed=len(keys),
                disputes=len(disputes), agreement=agreement, grades=final,
                counts={f: dict(Counter(r[f] for r in final.values())) for f in fields})


def metrics(original, result, predictions):
    """Require previously frozen classifications. Evaluate the exact agreed sample."""
    from sklearn.metrics import f1_score, precision_recall_fscore_support
    keys = list(original["items"])
    if (original["mode"] != "risk" or "grades" not in result or result["study"] != original["study"]
            or predictions["study"] != original["study"] or set(result["grades"]) != set(keys)
            or set(predictions["grades"]) != set(keys)):
        raise ValueError("Unresolved or mismatched risk study")
    for dataset in [result, predictions]:
        if any(set(g) != set(CATEGORIES) or any(v not in LABELS for v in g.values())
               for g in dataset["grades"].values()):
            raise ValueError("Malformed labels")
    report = {}
    for c in CATEGORIES:
        y, yh = [[data["grades"][k][c] for k in keys] for data in [result, predictions]]
        positive = [v != "None" for v in y]
        p, r, f, _ = precision_recall_fscore_support(positive, [v != "None" for v in yh],
                                                     average="binary", zero_division=0)
        report[c] = dict(positives=sum(positive), precision=p, recall=r, detection_f1=f if any(positive) else None,
                         severity_macro_f1=f1_score(y, yh, average="macro", labels=LABELS, zero_division=0))
    return dict(study=original["study"], n=len(keys), categories=report)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--edits", action="store_true", help="approved {contract_id,text,suggestion} rows")
    cli.add_argument("--reviews", nargs=2, type=Path)
    cli.add_argument("--resolution", type=Path)
    cli.add_argument("--predictions", type=Path)
    args = cli.parse_args()
    if (args.resolution or args.predictions) and not args.reviews:
        cli.error("Two reviews required")
    rows = read(args.source)
    if not args.edits:
        paths = [ROOT / "data/training/risk_dataset.json", *sorted((ROOT / "data/eval").glob("*_eval.json"))]
        rows = sample(rows, [r["text"] for p in paths for r in read(p)])
    original = packet(rows, "edit" if args.edits else "risk")
    out = original
    if args.reviews:
        out = reconcile(original, *map(read, args.reviews), read(args.resolution) if args.resolution else None)
        if args.predictions:
            out = metrics(original, out, read(args.predictions))
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
