"""Offline risk baseline. No APIs, model downloads or changes to deployed artifacts."""
import json
from pathlib import Path

import numpy as np
import sklearn
from threadpoolctl import threadpool_limits

from scripts.risk_split import load_split
from scripts.train_risk_classifier import load_dataset, train_and_evaluate

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "frontend-react/src/risk_report.json"
README = ROOT / "README.md"
BEGIN, END = "<!-- risk-report -->", "<!-- /risk-report -->"


def evaluate():
    rows, spec, folds = load_split()
    texts, labels = load_dataset(rows)
    with threadpool_limits(limits=1):
        scores = train_and_evaluate(np.array(texts), labels, spec, folds, baseline=True)
    return {
        "model": "TF-IDF + logistic regression",
        "sklearn": sklearn.__version__,
        "split_id": spec["split_id"],
        "dataset_sha256": spec["dataset_sha256"],
        "train": len(spec["train"]),
        "test": len(spec["test"]),
        "test_families": len({spec["families"][i] for i in spec["test"]}),
        "scores": scores,
    }


def render(result):
    lines = [
        BEGIN,
        f"**{result['model']}** · `{result['split_id']}` · {result['train']} training rows · "
        f"{result['test']} held-out rows from {result['test_families']} families",
        "",
        "| Category | Risk positives | Detection P | R | F1 | Severity macro P | R | F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for category, scores in result["scores"].items():
        detection = scores["detection"]
        values = [m[k] for m in (detection, scores["report"]["macro avg"])
                  for k in ("precision", "recall", "f1-score")]
        lines.append(f"| {category} | {detection['support']} | "
                     + " | ".join(f"{v:.3f}" for v in values) + " |")
    return "\n".join(lines + [END])


if __name__ == "__main__":
    result = evaluate()
    REPORT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    doc = README.read_text(encoding="utf-8")
    README.write_text(doc[:doc.index(BEGIN)] + render(result) + doc[doc.index(END) + len(END):],
                      encoding="utf-8")
