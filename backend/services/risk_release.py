"""Portable inference format for the grouped MiniLM + calibrated logistic models."""
import hashlib
import json
from types import SimpleNamespace

import numpy as np

from backend.models.embeddings import MODEL_NAME, EMBED_DIM, MODEL_REVISION

FORMAT = "alrm-grouped-sigmoid-v1"
LABELS = ["High", "Low", "Medium", "None"]  # sklearn LabelEncoder ordering
CATEGORIES = ["Compliance Risk", "Liability Risk", "Privacy/Data Risk",
              "Financial Risk", "Contractual Ambiguity"]


def sha256(data):
    return hashlib.sha256(data).hexdigest()


class SigmoidModel:
    """Multiclass logistic logits followed by per-class sigmoid calibration."""
    def __init__(self, params):
        size = len(LABELS)
        self.coef = np.asarray(params["coef"], dtype=float)
        self.bias = np.asarray(params["intercept"], dtype=float)
        self.a = np.asarray(params["a"], dtype=float)
        self.b = np.asarray(params["b"], dtype=float)
        if (self.coef.shape != (size, EMBED_DIM)
                or any(v.shape != (size,) for v in (self.bias, self.a, self.b))
                or not all(np.isfinite(v).all() for v in (self.coef, self.bias, self.a, self.b))):
            raise ValueError("Invalid grouped risk coefficients")

    def predict_proba(self, x):
        from scipy.special import expit

        logits = x @ self.coef.T + self.bias
        probs = expit(-(self.a * logits + self.b))
        total = probs.sum(axis=1, keepdims=True)
        return np.divide(probs, total, out=np.full_like(probs, 1 / len(LABELS)), where=total != 0)


def load_grouped(raw, expected_digest, encode):
    """Check release identity and a fixed public-data probe through the live encoder."""
    if sha256(raw) != expected_digest:
        raise ValueError("Risk release hash mismatch")
    release = json.loads(raw)
    if (release["format"] != FORMAT or release["labels"] != LABELS
            or release["encoder"] != MODEL_NAME or release["encoder_revision"] != MODEL_REVISION
            or set(release["models"]) != set(CATEGORIES)):
        raise ValueError("Incompatible grouped risk release")
    models = {cat: SigmoidModel(release["models"][cat]) for cat in CATEGORIES}
    probe = release["probe"]
    if not probe["texts"] or len(probe["texts"]) > 10:
        raise ValueError("Invalid risk release probe")
    features = encode(probe["texts"], normalize=True)
    if features is None or features.shape != (len(probe["texts"]), EMBED_DIM):
        raise ValueError("Unavailable or incompatible MiniLM encoder")
    for cat, model in models.items():
        expected = np.asarray(probe["probabilities"][cat], dtype=float)
        actual = model.predict_proba(features)
        if expected.shape != actual.shape or not np.allclose(expected, actual, atol=1e-4, rtol=0):
            raise ValueError("Risk release probability parity failed")
    return {
        "classifiers": models, "categories": CATEGORIES, "calibrated": True, "version": FORMAT,
        "encoders": {cat: SimpleNamespace(classes_=np.array(LABELS)) for cat in CATEGORIES},
        "identity": {"format": FORMAT, "sha256": expected_digest, "encoder": MODEL_NAME,
                     "split_id": release["split_id"], "dataset_sha256": release["dataset_sha256"],
                     "encoder_revision": MODEL_REVISION, "probe_passed": True},
    }
