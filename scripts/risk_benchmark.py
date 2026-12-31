"""Compare risk representations and export an auditable MiniLM development release."""
import argparse
from importlib import metadata
import json
from pathlib import Path
import platform

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, recall_score
from threadpoolctl import threadpool_limits

from backend.models.embeddings import EMBED_DIM, MODEL_NAME, MODEL_REVISION
from backend.services.risk_classifier import MIN_CONFIDENCE
from backend.services.risk_release import CATEGORIES, FORMAT, LABELS, load_grouped, sha256
from scripts.risk_split import MANIFEST, load_split
from scripts.train_risk_classifier import (
    SEVERITY_CLASSES, compute_ece, load_dataset, train_and_evaluate,
)


def write_json(path, obj):
    raw = (json.dumps(obj, indent=2, allow_nan=False) + "\n").encode()
    path.write_bytes(raw)
    return sha256(raw)


def versions():
    result = {"python": platform.python_version()}
    for name in ("numpy", "scipy", "scikit-learn", "sentence-transformers", "transformers", "torch"):
        try:
            result[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            result[name] = None
    return result


def fingerprint(spec):
    return {"dataset_sha256": spec["dataset_sha256"], "split_id": spec["split_id"],
            "split_sha256": sha256(MANIFEST.read_bytes()), "encoder": MODEL_NAME,
            "encoder_revision": MODEL_REVISION}


def check_vectors(x, spec):
    if (x.shape != (len(spec["families"]), EMBED_DIM) or x.dtype != np.float32
            or not np.allclose(np.linalg.norm(x, axis=1), 1.0, atol=1e-5)):
        raise ValueError("Expected finite unit-normalized development embeddings in manifest order")


def write_vectors(directory, x, spec):
    check_vectors(x, spec)
    path = directory / "risk_embeddings.npy"
    np.save(path, x, allow_pickle=False)
    record = {**fingerprint(spec), "encoding_versions": versions(),
              "vectors_sha256": sha256(path.read_bytes()), "shape": list(x.shape)}
    write_json(directory / "risk_embeddings.json", record)
    return record


def read_vectors(directory, spec):
    path = directory / "risk_embeddings.npy"
    record = json.loads((directory / "risk_embeddings.json").read_bytes())
    expected = {**fingerprint(spec), "vectors_sha256": sha256(path.read_bytes())}
    if any(record.get(k) != v for k, v in expected.items()):
        raise ValueError("Embedding provenance mismatch")
    x = np.load(path, allow_pickle=False)
    check_vectors(x, spec)
    return x, record


def grouped_release(dense, vectors, texts, metadata, directory, verify_live):
    """Serialize only the multilabel MiniLM head. No arbitrary code deserialization."""
    classifiers, encoders, _ = dense
    probe = {"texts": texts[:5], "probabilities": {}}
    models = {}
    for cat in CATEGORIES:
        clf = classifiers[cat]
        calibrated, = clf.calibrated_classifiers_
        if (encoders[cat].classes_.tolist() != LABELS
                or calibrated.estimator.classes_.tolist() != list(range(len(LABELS)))
                or clf.method != "sigmoid"):
            raise ValueError("Unexpected class order or calibration method")
        models[cat] = {
            "coef": calibrated.estimator.coef_.tolist(),
            "intercept": calibrated.estimator.intercept_.tolist(),
            "a": [float(c.a_) for c in calibrated.calibrators],
            "b": [float(c.b_) for c in calibrated.calibrators],
        }
        probe["probabilities"][cat] = clf.predict_proba(vectors[:5]).tolist()
    release = {**metadata, "format": FORMAT, "labels": LABELS, "probe": probe,
               "fit_versions": versions(), "models": models}
    raw = (json.dumps(release, separators=(",", ":"), allow_nan=False) + "\n").encode()
    digest = sha256(raw)
    if verify_live:
        from backend.models.embeddings import encode
    else:
        def encode(rows, normalize):
            return vectors[:len(rows)]
    loaded = load_grouped(raw, digest, encode)
    max_error = max(float(np.abs(loaded["classifiers"][cat].predict_proba(vectors)
                                 - classifiers[cat].predict_proba(vectors)).max())
                    for cat in CATEGORIES)
    if not np.isfinite(max_error) or max_error > 1e-8:
        raise ValueError("Export changed development probabilities")
    (directory / "grouped_release.json").write_bytes(raw)
    return {"sha256": digest, "max_probability_difference": max_error, "rows": len(texts),
            "live_encoder_probe": verify_live}


def hybrid_input(texts, vectors):
    # ColumnTransformer receives an array of (raw text, normalized embedding) pairs.
    x = np.empty((len(texts), 2), dtype=object)
    x[:, 0] = texts
    x[:, 1] = list(vectors)
    return x


def choose_by_category(metrics):
    # Deterministic tie-break by candidate insertion order, using training folds ONLY.
    return {cat: max(metrics, key=lambda name: metrics[name][cat]["cv_score"]) for cat in CATEGORIES}


def diagnostics(prob, truth, test, groups):
    """Preserve the published argmax definition and report the API threshold separately."""
    labels = np.array(LABELS)
    pred = labels[prob.argmax(axis=1)]
    actual = truth != "None"
    risk = 1 - prob[:, LABELS.index("None")]
    api = risk >= MIN_CONFIDENCE
    missed = actual & (pred == "None")
    families = np.asarray(groups)[test]
    _, labels_idx, counts = np.unique(families, return_inverse=True, return_counts=True)
    weights = 1.0 / counts[labels_idx]  # total weight of one per held-out family
    ece, _ = compute_ece(np.searchsorted(labels, truth), prob)
    return {
        "detection_f1": float(f1_score(actual, pred != "None", zero_division=0)),
        "positive_rows": int(actual.sum()),
        "positive_families": len(set(families[actual])),
        "family_balanced_f1": float(f1_score(actual, pred != "None", sample_weight=weights,
                                              zero_division=0)),
        "family_balanced_api_f1": float(f1_score(actual, api, sample_weight=weights, zero_division=0)),
        "api_missed_risk_rows": [int(i) for i in np.asarray(test)[actual & ~api]],
        "api_missed_families": sorted(set(families[actual & ~api].tolist())),
        "detection_recall": float(recall_score(actual, pred != "None", zero_division=0)),
        "severity_macro_f1": float(f1_score(truth, pred, labels=SEVERITY_CLASSES,
                                            average="macro", zero_division=0)),
        "api_detection_f1": float(f1_score(actual, api, zero_division=0)),
        "api_recall": float(recall_score(actual, api, zero_division=0)),
        "risk_brier": float(np.mean((risk - actual) ** 2)),
        "severity_top_label_ece": ece,
        "confusion": confusion_matrix(truth, pred, labels=SEVERITY_CLASSES).tolist(),
        "missed_risk_rows": [int(i) for i in np.asarray(test)[missed]],
        "missed_families": sorted({groups[i] for i in np.asarray(test)[missed]}),
    }


def summarize(items):
    return {k: float(np.mean([item[k] for item in items.values()]))
            for k in ("detection_f1", "severity_macro_f1", "api_detection_f1",
                      "risk_brier", "severity_top_label_ece", "family_balanced_f1",
                      "family_balanced_api_f1")}


def compare(rows, spec, folds, vectors, metadata, directory, *, dense=None, verify_live=False):
    texts, labels = load_dataset(rows)
    test = spec["test"]
    candidates = {"tfidf": np.array(texts)}
    if vectors is not None:
        check_vectors(vectors, spec)
        candidates.update(minilm=vectors, hybrid=hybrid_input(texts, vectors))
    results, metrics = {}, {}
    for name, x in candidates.items():
        if name == "minilm" and dense is not None:
            fit = dense
        else:
            fit = train_and_evaluate(x, labels, spec, folds, return_models=True,
                                     features="dense" if name == "minilm" else name)
        classifiers, encoders, scores = fit
        metrics[name] = scores
        if name == "minilm":
            dense = fit
        items = {}
        for j, cat in enumerate(CATEGORIES):
            if encoders[cat].classes_.tolist() != LABELS:
                raise ValueError("Unexpected label order")
            prob = classifiers[cat].predict_proba(x[test])
            detail = diagnostics(prob, labels[test, j], test, spec["families"])
            items[cat] = {**detail, "inner_severity_macro_f1": scores[cat]["cv_score"],
                          "C": scores[cat]["best_C"]}
        results[name] = {"mean": summarize(items), "categories": items}
    report = {**metadata, "fit_versions": versions(), "train": len(spec["train"]),
              "test": len(test), "api_risk_threshold": MIN_CONFIDENCE,
              "confusion_labels": SEVERITY_CLASSES, "models": results}
    if vectors is not None:
        choices = choose_by_category(metrics)
        selected = {c: results[choices[c]]["categories"][c] for c in CATEGORIES}
        results["inner_selected"] = {"mean": summarize(selected), "choices": choices,
                                     "categories": selected}
        report["portable_minilm"] = grouped_release(dense, vectors, texts, metadata, directory,
                                                    verify_live)
    write_json(directory / "comparison.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--cache", type=Path, help="directory with frozen vectors and their manifest")
    group.add_argument("--lexical-only", action="store_true", help="run TF-IDF without MiniLM")
    parser.add_argument("--output", type=Path, required=True, help="new directory for results")
    args = parser.parse_args()
    rows, spec, folds = load_split()
    if args.cache:
        vectors, metadata = read_vectors(args.cache, spec)
    else:
        vectors, metadata = None, fingerprint(spec)
        del metadata["encoder"], metadata["encoder_revision"]
    args.output.mkdir(parents=True)
    with threadpool_limits(limits=1):
        report = compare(rows, spec, folds, vectors, metadata, args.output)
    print(json.dumps({k: v["mean"] for k, v in report["models"].items()}, indent=2))


if __name__ == "__main__":
    main()
