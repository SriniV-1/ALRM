"""Freeze and verify family-disjoint risk splits before any model fitting."""
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts.generate_training_data import generate_dataset

ROOT = Path(__file__).resolve().parents[1] / "data/training"
DATA = ROOT / "risk_dataset.json"
MANIFEST = ROOT / "risk_split_v1.json"

# One parent per canonical seed in canonical_seeds.json, in original order.
# Reviewed against the generator banks, including paraphrases with changed labels.
SEED_PARENTS = """
liab-High-0 liab-High-1 liab-High-2 liab-High-5 liab-High-3 liab-Medium-0 liab-High-4 liab-Low-1
comp-High-0 comp-High-7 comp-High-6 comp-High-2 comp-Medium-2 comp-High-4 comp-High-1
priv-High-0 priv-High-1 priv-High-2 priv-High-3 priv-High-4 priv-Medium-0 priv-Medium-1 priv-High-5
fin-High-0 fin-High-1 fin-High-2 fin-High-3 fin-High-4 fin-High-8 fin-Medium-2
amb-High-0 amb-High-1 amb-Medium-0 amb-Medium-1 amb-Medium-2 amb-High-2 amb-Medium-3
""".split()

# Related generator parents beyond the built-in slot substitutions.
RELATED = [
    ("amb-High-2", "amb-High-6"), ("amb-Low-0", "neutral-5"),
    ("neutral-0", "neutral-46"), ("neutral-14", "neutral-45"),
    ("liab-High-5", "liab-High-7"), ("liab-Medium-0", "liab-Medium-3"),
    ("fin-High-4", "fin-High-7"), ("fin-High-3", "fin-High-6"),
    ("fin-High-8", "fin-Medium-1"), ("fin-Low-0", "fin-Medium-3"),
]


def families(rows):
    """Merge parents transitively. Preserve original source, labels and row order."""
    parents = {row["parent"] for row in rows}
    aliases = {p: p for p in parents}

    def merge(a, b):
        left, right = aliases[a], aliases[b]
        for key, value in aliases.items():
            if value == right:
                aliases[key] = left

    for i, parent in enumerate(SEED_PARENTS):
        merge(parent, f"seed-{i}")
    for pair in RELATED:
        merge(*pair)
    seen = {}
    for row in rows:
        text = " ".join(row["text"].casefold().split())
        merge(seen.setdefault(text, row["parent"]), row["parent"])
    return [aliases[row["parent"]] for row in rows]


def freeze(rows):
    """Assign entire families by label profile without inspecting model results."""
    groups = families(rows)
    profiles = defaultdict(set)
    for row, group in zip(rows, groups):
        if row["source"] == "canonical":  # The generator parent defines the stratum.
            continue
        profiles[group].update((k, v) for k, v in row["labels"].items() if v)
    strata = defaultdict(list)
    for group, labels in profiles.items():
        # Rare multi-label profiles are pooled to avoid singleton strata.
        key = tuple(sorted(labels)) if len(labels) < 2 else "multi"
        strata[key].append(group)
    rng = random.Random(42)
    assignments = {}
    for names in strata.values():
        rng.shuffle(names)
        start = rng.randrange(3)
        for i, name in enumerate(names):
            assignments[name] = -1 if i < max(1, round(len(names) / 5)) else (start + i) % 3
    return {
        "split_id": "risk-families-v1",
        "dataset_sha256": hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
        "families": groups,
        "train": [i for i, group in enumerate(groups) if assignments[group] >= 0],
        "test": [i for i, group in enumerate(groups) if assignments[group] < 0],
        "validation": [[i for i, g in enumerate(groups) if assignments[g] == k] for k in range(3)],
    }


def verify_partition(rows, groups, train, test, expected):
    if (not train or not test or any(type(i) is not int for i in train + test)
            or sorted(train + test) != sorted(expected)):
        raise ValueError("Missing, invalid or repeated row indices")
    if {rows[i]["text"] for i in train} & {rows[i]["text"] for i in test}:
        raise ValueError("Shared risk text")
    if {groups[i] for i in train} & {groups[i] for i in test}:
        raise ValueError("Shared risk family")


def load_split():
    rows = json.loads(DATA.read_text(encoding="utf-8"))
    generated = generate_dataset()
    if rows != [{k: v for k, v in r.items() if k != "parent"} for r in generated]:
        raise ValueError("Dataset differs from generator replay. Review provenance before training.")
    spec = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if spec != freeze(generated):
        raise ValueError("Frozen risk split differs from reviewed assignments")
    train, test, groups = spec["train"], spec["test"], spec["families"]
    verify_partition(rows, groups, train, test, range(len(rows)))
    folds = []
    for val in spec["validation"]:
        fit = sorted(set(train) - set(val))
        verify_partition(rows, groups, fit, val, train)
        # sklearn receives train-relative indices for both tuning and calibration.
        mask = np.isin(train, val)
        folds.append((np.flatnonzero(~mask), np.flatnonzero(mask)))
    return rows, spec, folds


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true", help="write manifest before tuning")
    if parser.parse_args().freeze:
        MANIFEST.write_text(json.dumps(freeze(generate_dataset()), indent=2) + "\n", encoding="utf-8")
    rows, spec, folds = load_split()
    print(spec["split_id"], len(set(spec["families"])), "families",
          len(spec["train"]), "train", len(spec["test"]), "test", len(folds), "inner folds")
