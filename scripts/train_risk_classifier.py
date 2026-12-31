"""
Risk Classifier Training Pipeline
──────────────────────────────────
Trains a multi-label risk classifier on sentence embeddings.

Architecture:
  Input:  clause text → all-MiniLM-L6-v2 embedding (384-dim)
  Model:  5 independent LogisticRegression classifiers (one per risk category)
  Output: per-category severity prediction (None / Low / Medium / High)

The model replaces the hardcoded regex rules in risk_analyzer.py while
keeping the same output interface (category + severity per clause).

Usage:
    python -m scripts.train_risk_classifier
"""
import json
import logging
import pickle
import sys
import time
from pathlib import Path

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "data" / "training" / "risk_dataset.json"
MODEL_PATH = PROJECT_ROOT / "data" / "models" / "risk_classifier.pkl"

CATEGORIES = [
    "Compliance Risk",
    "Liability Risk",
    "Privacy/Data Risk",
    "Financial Risk",
    "Contractual Ambiguity",
]

SEVERITY_CLASSES = ["None", "Low", "Medium", "High"]

CALIBRATION_DATA_PATH = PROJECT_ROOT / "data" / "models" / "calibration_data.json"


def compute_ece(y_true, y_prob, n_bins=10):
    """
    Compute Expected Calibration Error (ECE).

    For each confidence bucket, measures the gap between predicted confidence
    and actual accuracy, weighted by the number of samples in each bucket.

    Args:
        y_true: array of true class indices (int)
        y_prob: array of predicted probability vectors (n_samples, n_classes)
        n_bins: number of equal-width bins from 0 to 1

    Returns:
        ece: float, the expected calibration error
        bucket_data: list of dicts with per-bucket stats
    """
    # Get predicted class and its confidence
    predicted_classes = np.argmax(y_prob, axis=1)
    confidences = np.max(y_prob, axis=1)
    accuracies = (predicted_classes == y_true).astype(float)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bucket_data = []

    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        mask = (confidences > lo) & (confidences <= hi)
        count = mask.sum()

        if count == 0:
            bucket_data.append({
                "bin": f"{lo:.1f}-{hi:.1f}",
                "count": 0,
                "avg_confidence": 0.0,
                "avg_accuracy": 0.0,
                "gap": 0.0,
            })
            continue

        avg_conf = confidences[mask].mean()
        avg_acc = accuracies[mask].mean()
        gap = abs(avg_acc - avg_conf)
        ece += gap * (count / len(confidences))

        bucket_data.append({
            "bin": f"{lo:.1f}-{hi:.1f}",
            "count": int(count),
            "avg_confidence": round(float(avg_conf), 4),
            "avg_accuracy": round(float(avg_acc), 4),
            "gap": round(float(gap), 4),
        })

    return round(float(ece), 4), bucket_data


def load_dataset(data):
    """Load the training dataset and extract texts + label matrices."""

    texts = [d["text"] for d in data]

    # Build label matrix: (n_samples, n_categories) with severity strings
    labels = []
    for d in data:
        row = []
        for cat in CATEGORIES:
            sev = d["labels"].get(cat)
            row.append(sev if sev is not None else "None")
        labels.append(row)

    return texts, np.array(labels)


def encode_texts(texts):
    """Encode texts using the same MiniLM model used in production."""
    sys.path.insert(0, str(PROJECT_ROOT))
    from backend.models.embeddings import encode as embed_encode, is_available

    if not is_available():
        raise RuntimeError("Embedding model not available. Install sentence-transformers.")

    log.info(f"Encoding {len(texts)} texts with MiniLM-L6-v2...")
    t0 = time.monotonic()
    embeddings = embed_encode(texts, normalize=True)
    elapsed = time.monotonic() - t0
    log.info(f"Encoded in {elapsed:.1f}s → shape {embeddings.shape}")
    return embeddings


def train_and_evaluate(X, y_matrix, spec, folds, *, baseline=False, seed=42,
                       features="dense", return_models=False):
    """
    Train per-category classifiers with cross-validated hyperparameter
    selection and a final held-out test evaluation.
    """
    from sklearn.model_selection import cross_val_score
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import make_pipeline
    from sklearn.linear_model import LogisticRegression
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.preprocessing import LabelEncoder
    from sklearn.metrics import classification_report, precision_recall_fscore_support

    if baseline:
        features = "tfidf"
    if features not in {"dense", "tfidf", "hybrid"}:
        raise ValueError("Unknown risk representation")
    train, test = spec["train"], spec["test"]
    X_train, X_test = X[train], X[test]
    y_train, y_test = y_matrix[train], y_matrix[test]

    def estimator(c):
        model = LogisticRegression(max_iter=2000, C=c, class_weight="balanced",
                                   random_state=seed, solver="lbfgs")
        # Refit vocabulary and IDF within each inner split.
        if features == "hybrid":
            from sklearn.compose import ColumnTransformer
            from sklearn.preprocessing import FunctionTransformer
            columns = ColumnTransformer([
                ("lexical", TfidfVectorizer(), 0),
                ("dense", FunctionTransformer(np.vstack), 1),
            ], sparse_threshold=1.0)
            return make_pipeline(columns, model)
        return make_pipeline(TfidfVectorizer(), model) if features == "tfidf" else model

    log.info(f"Train: {len(X_train)} | Test: {len(X_test)}")

    classifiers = {}
    encoders = {}
    metrics = {}

    for i, cat in enumerate(CATEGORIES):
        log.info(f"\n{'─' * 50}")
        log.info(f"Training: {cat}")

        y_col_train = y_train[:, i]
        y_col_test = y_test[:, i]

        # Encode labels
        le = LabelEncoder()
        le.fit(SEVERITY_CLASSES)
        y_enc_train = le.transform(y_col_train)
        y_enc_test = le.transform(y_col_test)

        # Hyperparameter search over C values using cross-validation
        best_c, best_cv_score = 1.0, 0.0
        for c_val in [0.1, 0.5, 1.0, 5.0, 10.0]:
            scores = cross_val_score(estimator(c_val), X_train, y_enc_train,
                                     cv=folds, scoring="f1_macro", error_score="raise")
            mean_score = scores.mean()
            if mean_score > best_cv_score:
                best_cv_score = mean_score
                best_c = c_val

        log.info(f"  Best C={best_c} (CV macro F1={best_cv_score:.3f})")

        # Train final classifier with best C, wrapped in Platt scaling
        # Pool group-disjoint out-of-fold predictions for sigmoid calibration.
        # Individual validation folds can lack a rare severity class.
        clf = CalibratedClassifierCV(estimator(best_c), method="sigmoid",
                                     cv=folds, ensemble=False)
        clf.fit(X_train, y_enc_train)

        # Evaluate on held-out test set
        y_pred = clf.predict(X_test)
        y_pred_labels = le.inverse_transform(y_pred)
        y_true_labels = le.inverse_transform(y_enc_test)

        # Per-class report
        report = classification_report(
            y_true_labels, y_pred_labels,
            labels=SEVERITY_CLASSES,
            zero_division=0,
            output_dict=True,
        )

        # Binary detection: did the model correctly identify "has risk" vs "no risk"?
        y_binary_true = (y_col_test != "None").astype(int)
        y_binary_pred = (y_pred_labels != "None").astype(int)
        precision, recall, detection_f1, support = precision_recall_fscore_support(
            y_binary_true, y_binary_pred, labels=[1], zero_division=0
        )
        detection_f1 = detection_f1[0]
        macro_f1 = report["macro avg"]["f1-score"]

        metrics[cat] = {
            "detection": {"support": int(support[0]), "precision": float(precision[0]),
                          "recall": float(recall[0]), "f1-score": float(detection_f1)},
            "detection_f1": round(detection_f1, 3),
            "severity_macro_f1": round(macro_f1, 3),
            "best_C": best_c,
            "cv_score": round(best_cv_score, 3),
            "report": report,
        }

        log.info(f"  Detection F1 (risk vs no-risk): {detection_f1:.3f}")
        log.info(f"  Severity macro F1:              {macro_f1:.3f}")

        # Print confusion summary
        for cls in ["High", "Medium", "Low"]:
            if cls in report and report[cls]["support"] > 0:
                log.info(f"    {cls}: P={report[cls]['precision']:.2f} R={report[cls]['recall']:.2f} F1={report[cls]['f1-score']:.2f} (n={report[cls]['support']})")

        classifiers[cat] = clf
        encoders[cat] = le

    if return_models:
        return classifiers, encoders, metrics
    if baseline:
        return metrics

    # ── Compute calibration data across all categories ──
    calibration_info = {}
    all_y_true = []
    all_y_prob = []

    for i, cat in enumerate(CATEGORIES):
        clf = classifiers[cat]
        le = encoders[cat]
        y_enc_test = le.transform(y_test[:, i])
        y_prob = clf.predict_proba(X_test)

        cat_ece, cat_buckets = compute_ece(y_enc_test, y_prob)
        calibration_info[cat] = {
            "ece": cat_ece,
            "buckets": cat_buckets,
        }
        log.info(f"  {cat} ECE: {cat_ece:.4f}")

        all_y_true.append(y_enc_test)
        all_y_prob.append(y_prob)

    # Overall ECE (concatenated across categories)
    concat_y_true = np.concatenate(all_y_true)
    concat_y_prob = np.concatenate(all_y_prob)
    overall_ece, overall_buckets = compute_ece(concat_y_true, concat_y_prob)

    calibration_info["overall"] = {
        "ece": overall_ece,
        "buckets": overall_buckets,
    }
    log.info(f"  Overall ECE: {overall_ece:.4f}")

    # Save calibration data
    CALIBRATION_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CALIBRATION_DATA_PATH, "w") as f:
        json.dump(calibration_info, f, indent=2)
    log.info(f"Calibration data saved to {CALIBRATION_DATA_PATH}")

    return classifiers, encoders, metrics, (X_train, X_test, y_train, y_test)


def generate_canonical_clauses(texts, X, y_matrix):
    """
    Auto-select representative training examples as canonical clauses
    for the semantic similarity layer. Replaces the hand-curated knowledge base.

    For each (category, severity) pair:
      1. Compute the embedding centroid for that group
      2. Select the example closest to the centroid (most representative)
      3. Auto-extract keywords (top distinctive words)
      4. Generate a rationale from the category and severity

    Saves to data/models/canonical_clauses.json
    """
    from collections import Counter
    import re as _re
    import string

    CANONICAL_PATH = PROJECT_ROOT / "data" / "models" / "canonical_clauses.json"

    # Common stop words to exclude from keyword extraction
    STOP_WORDS = {
        "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
        "of", "with", "by", "from", "is", "are", "was", "were", "be", "been",
        "being", "have", "has", "had", "do", "does", "did", "will", "would",
        "could", "should", "may", "might", "shall", "can", "this", "that",
        "these", "those", "it", "its", "not", "no", "nor", "any", "all",
        "each", "every", "such", "as", "if", "than", "so", "very", "just",
        "only", "also", "both", "either", "neither", "other", "same",
        "including", "without", "within", "under", "upon", "into",
        "between", "through", "during", "before", "after", "above", "below",
        "party", "parties", "agreement", "shall", "must", "pursuant",
        "herein", "hereto", "thereof", "hereby", "provider", "customer",
        "company", "services", "service", "section", "provided", "respect",
    }

    # Rationale templates by category
    RATIONALE_TEMPLATES = {
        "Compliance Risk": {
            "High": "creates significant regulatory compliance exposure with potential penalties",
            "Medium": "introduces compliance obligations that require careful monitoring",
            "Low": "references compliance standards that should be reviewed",
        },
        "Liability Risk": {
            "High": "shifts substantial liability or eliminates legal protections",
            "Medium": "limits legal recourse or caps recovery in ways that need review",
            "Low": "contains liability-related language worth noting",
        },
        "Privacy/Data Risk": {
            "High": "involves personal data handling that triggers major privacy law obligations",
            "Medium": "includes data practices requiring privacy compliance review",
            "Low": "references data handling that may implicate privacy requirements",
        },
        "Financial Risk": {
            "High": "creates significant financial exposure or lock-in risk",
            "Medium": "introduces financial obligations or restrictions worth reviewing",
            "Low": "contains financial terms that should be monitored",
        },
        "Contractual Ambiguity": {
            "High": "uses vague or one-sided language that undermines contractual certainty",
            "Medium": "contains ambiguous terms that could lead to interpretation disputes",
            "Low": "includes imprecise language worth clarifying",
        },
    }

    def _extract_keywords(text, n=5):
        """Extract top N distinctive words from a clause."""
        words = _re.findall(r'\b[a-z]{3,}\b', text.lower())
        words = [w for w in words if w not in STOP_WORDS]
        counts = Counter(words)
        return [w for w, _ in counts.most_common(n)]

    canonicals = []
    clause_id_counter = 0

    for cat_idx, cat in enumerate(CATEGORIES):
        # Get all examples with a non-None severity for this category
        cat_examples = []
        for i, text in enumerate(texts):
            sev = y_matrix[i, cat_idx]
            if sev != "None":
                cat_examples.append((i, text, sev))

        if not cat_examples:
            continue

        # Group by severity
        sev_groups = {}
        for i, text, sev in cat_examples:
            sev_groups.setdefault(sev, []).append((i, text))

        # For each severity level, select representative examples
        # Pick up to 3 per severity for High, 2 for Medium, 1 for Low
        max_per_sev = {"High": 3, "Medium": 2, "Low": 1}

        for sev in ["High", "Medium", "Low"]:
            examples = sev_groups.get(sev, [])
            if not examples:
                continue

            n_select = min(max_per_sev.get(sev, 2), len(examples))
            indices = [idx for idx, _ in examples]
            embeddings = X[indices]

            # Compute centroid
            centroid = embeddings.mean(axis=0, keepdims=True)

            # Compute distances to centroid
            # Using cosine distance (1 - cosine_similarity)
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            normed = embeddings / norms
            centroid_norm = centroid / (np.linalg.norm(centroid) or 1.0)
            similarities = (normed @ centroid_norm.T).flatten()

            # Select top-N closest to centroid
            top_indices = np.argsort(-similarities)[:n_select]

            for rank, sel_idx in enumerate(top_indices):
                orig_idx = indices[sel_idx]
                text = texts[orig_idx]

                # Generate a short category prefix for the ID
                prefix = cat.split()[0][:4].upper()
                clause_id_counter += 1
                cid = f"{prefix}_{clause_id_counter:02d}"

                keywords = _extract_keywords(text)
                rationale = RATIONALE_TEMPLATES.get(cat, {}).get(
                    sev, f"raises {cat.lower()} concerns"
                )

                canonicals.append({
                    "id": cid,
                    "category": cat,
                    "severity": sev,
                    "text": text,
                    "keywords": keywords,
                    "rationale": rationale,
                    "auto_generated": True,
                })

    # Save
    CANONICAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CANONICAL_PATH, "w") as f:
        json.dump(canonicals, f, indent=2)

    log.info(f"\nGenerated {len(canonicals)} canonical clauses → {CANONICAL_PATH}")

    # Category breakdown
    from collections import Counter as Ctr
    cat_counts = Ctr(c["category"] for c in canonicals)
    for cat, count in sorted(cat_counts.items()):
        log.info(f"  {cat}: {count} canonical examples")

    return canonicals


def save_model(classifiers, encoders, metrics, spec):
    """Save the trained model bundle."""
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    bundle = {
        "classifiers": classifiers,
        "encoders": encoders,
        "categories": CATEGORIES,
        "severity_classes": SEVERITY_CLASSES,
        "metrics": metrics,
        "version": "2.1",
        "split_id": spec["split_id"],
        "dataset_sha256": spec["dataset_sha256"],
        "calibrated": True,
    }

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(bundle, f)

    size_kb = MODEL_PATH.stat().st_size / 1024
    log.info(f"\nModel saved to {MODEL_PATH} ({size_kb:.1f} KB)")


def main(*, benchmark=False):
    print("=" * 60)
    print("RISK CLASSIFIER TRAINING")
    print("=" * 60)

    # Load data
    from scripts.risk_split import load_split
    rows, spec, folds = load_split()
    texts, y_matrix = load_dataset(rows)
    log.info(f"Dataset: {len(texts)} examples, {len(CATEGORIES)} categories")

    # Encode
    X = encode_texts(texts)

    # Train and evaluate
    classifiers, encoders, metrics, splits = train_and_evaluate(X, y_matrix, spec, folds)

    # Summary
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)

    detection_f1s = []
    severity_f1s = []
    for cat in CATEGORIES:
        m = metrics[cat]
        detection_f1s.append(m["detection_f1"])
        severity_f1s.append(m["severity_macro_f1"])
        print(f"  {cat}:")
        print(f"    Detection F1:     {m['detection_f1']:.3f}")
        print(f"    Severity macro F1: {m['severity_macro_f1']:.3f}")

    avg_det = sum(detection_f1s) / len(detection_f1s)
    avg_sev = sum(severity_f1s) / len(severity_f1s)
    print(f"\n  Average detection F1:     {avg_det:.3f}")
    print(f"  Average severity macro F1: {avg_sev:.3f}")

    # Generate canonical clauses for semantic layer (replaces hand-curated KB)
    train = spec["train"]
    generate_canonical_clauses([texts[i] for i in train], X[train], y_matrix[train])

    # Save
    save_model(classifiers, encoders, metrics, spec)
    import sklearn
    report = {
        "model": "all-MiniLM-L6-v2 + calibrated logistic regression",
        "sklearn": sklearn.__version__,
        "split_id": spec["split_id"],
        "dataset_sha256": spec["dataset_sha256"],
        "train": len(train), "test": len(spec["test"]),
        "test_families": len({spec["families"][i] for i in spec["test"]}),
        "scores": metrics,
    }
    MODEL_PATH.with_name("grouped_scores.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    if benchmark:
        from scripts.risk_benchmark import compare, write_vectors
        directory = MODEL_PATH.parent
        metadata = write_vectors(directory, X, spec)
        compare(rows, spec, folds, X, metadata, directory,
                dense=(classifiers, encoders, metrics), verify_live=True)
    print("=" * 60)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="store_true", help="compare features and export a checked release")
    main(**vars(parser.parse_args()))
