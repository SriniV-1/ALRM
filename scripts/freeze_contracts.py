"""Freeze grouped classifier outputs before receiving external reviewer grades."""
import argparse
import json
from pathlib import Path

import numpy as np

from backend.models.embeddings import encode
from backend.services.risk_classifier import MIN_CONFIDENCE, RELEASE_PATH
from backend.services.risk_release import CATEGORIES, LABELS, load_grouped
from scripts.contract_review import read, digest


def predict(blank, bundle, vectors):
    if blank.get("mode") != "risk" or not blank["items"]:
        raise ValueError("Expected a risk study")
    ids = list(blank["items"])
    if len(ids) != len(vectors):
        raise ValueError("Embedding count mismatch")
    output = dict(study=blank["study"], release=bundle["identity"], threshold=MIN_CONFIDENCE,
                  grades={k: {} for k in ids}, risk_probabilities={k: {} for k in ids})
    for cat in CATEGORIES:
        scores = bundle["classifiers"][cat].predict_proba(vectors)
        if (scores.shape != (len(ids), len(LABELS)) or not np.isfinite(scores).all()
                or np.any(scores < 0) or not np.allclose(scores.sum(axis=1), 1)):
            raise ValueError("Invalid classifier probabilities")
        for k, row in zip(ids, scores):
            risk = float(1 - row[LABELS.index("None")])
            choice = LABELS[int(row[:3].argmax())] if risk >= MIN_CONFIDENCE else "None"
            output["grades"][k][cat] = choice
            output["risk_probabilities"][k][cat] = risk
    return output


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("packet", type=Path)
    cli.add_argument("sha256")
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    blank = read(args.packet)
    for k, item in blank["items"].items():
        if digest({"text": item["text"]})[:24] != k or any(v is not None for v in item["grades"].values()):
            raise ValueError("Require an unchanged, ungraded packet")
    bundle = load_grouped(RELEASE_PATH.read_bytes(), args.sha256, encode)
    vectors = encode([item["text"] for item in blank["items"].values()])
    if vectors is None:
        raise RuntimeError("MiniLM unavailable")
    report = predict(blank, bundle, vectors)
    with args.output.open("x") as f:
        json.dump(report, f, indent=2, sort_keys=True, allow_nan=False)


if __name__ == "__main__":
    main()
