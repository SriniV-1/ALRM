# Risk classifier development results

The [comparison report](../data/models/comparison.json) uses 483 training rows
and 134 held-out rows across 30 clause families in
[risk-families-v1](../data/training/risk_split_v1.json). These are generated
and seed clauses. This development set has been inspected before. It cannot
estimate performance on independently annotated contracts.

## Two decisions give different rankings

The historical detection metric counts an example as a risk when the highest
probability severity is Low, Medium or High. The deployed classifier code uses
a different decision rule. It requires **1 − P(None) ≥ 0.55**, then chooses
the highest probability risk severity. This threshold was already present
before the comparison. The columns below use the same five categories, fitted
classifiers and development rows. They exclude the additional rules, semantic
retrieval and merging in the full application.

| Classifier | Detection F1, argmax | Detection F1, threshold | Threshold F1, equal family weight | Severity macro F1 | Risk Brier ↓ | Top-label ECE ↓ |
|---|---:|---:|---:|---:|---:|---:|
| TF-IDF | .638 | .685 | .732 | .406 | .062 | .110 |
| MiniLM | .780 | .782 | .815 | .443 | .041 | .087 |
| TF-IDF + MiniLM | .719 | .841 | .857 | .428 | .040 | .108 |
| Per-category inner selection | .757 | .768 | .805 | .432 | .040 | .086 |

Each number is an unweighted mean of five category metrics. Row weights default
to one. For the sensitivity check, each row gets weight 1 / family size.
Severity uses four classes including None. Brier uses the binary probability
of any risk. The 10-bin expected calibration error uses confidence in the most
likely severity. The two probability metrics measure different outcomes.

Each model fits balanced logistic regression. Three preassigned family-disjoint
training folds tune C over 0.1, 0.5, 1, 5 and 10 by severity macro F1, then supply
out-of-fold logits for sigmoid calibration. Each fold fits its own vocabulary
and IDF. Hybrid features concatenate normalized MiniLM and TF-IDF vectors.
The selector takes the largest stored inner severity score per category
(three decimals, ties favor TF-IDF then MiniLM). It chose hybrid for compliance
and privacy, MiniLM elsewhere. The selector never consults outer scores.
These comparisons are exploratory because the development labels were already
used to diagnose previous models.

### Contractual ambiguity

The 16 positive rows represent only four families. At argmax, MiniLM detects
3/16, all from the same High family. It misses every Low and Medium example.
At 0.55, MiniLM detects 2/16, hybrid 9/16 and TF-IDF 11/16. Hybrid gains six
near-identical Medium examples about open-ended services. Five missed Low
examples repeat an entire-agreement sentence. Two further misses come from
the same multi-label family. See the error indices, family IDs and confusion
matrices in the report. Further evaluation should prioritize independently
labeled scope, discretionary changes, integration language and mixed-risk
clauses. The threshold gain alone is insufficient to switch production models.

## Reproduce and inspect

Use a disposable checkout for a full refit. The existing training entry point
replaces local model files and regenerates canonical clauses. The optional
benchmark also exports a portable MiniLM head, group diagnostics and a cache
of just the 617 development vectors. These local files stay private. CI retains the existing score reports. No external contracts or user submissions enter them.

```sh
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m scripts.train_risk_classifier --benchmark
python -m scripts.risk_benchmark --cache data/models --output /tmp/new-risk-run
python -m scripts.risk_benchmark --lexical-only --output /tmp/new-lexical-run
python -m unittest tests.test_risk_benchmark tests.test_risk_split
```

Use a fresh output directory for each replay. The cache needs risk_embeddings.npy
and risk_embeddings.json together. The reader checks the dataset, split,
encoder revision, array digest, dimensions, finite values and normalization.
It reads NumPy vectors without pickle. A cache replay can reproduce scores
without Torch or a transformer download. Its probe uses cached vectors and
records `live_encoder_probe: false`. The full run also compares a fresh
five-clause encoding against probabilities from the original batch.

The pinned encoder is [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41).
For a trusted offline snapshot, set ALRM_MINILM_PATH to the same revision and
HF_HUB_OFFLINE=1. The report includes training and encoder package versions,
input hashes, split and model identity. Numerical roundoff can vary by platform.

## Inspect or promote the grouped release

The locally generated data/models/grouped_release.json contains only the
MiniLM logistic coefficients, sigmoid parameters, provenance and five
development probes. The exported head reproduced the original scikit-learn
probabilities over all 617 embeddings across all five categories with zero
maximum absolute difference in this run. The export enforces a 1e-8 tolerance.
No experiment automatically promotes a model.

For a reviewed test deployment, install the verified private head at
data/models/grouped_release.json, then set ALRM_RISK_RELEASE_SHA256 to the
`portable_minilm.sha256` value in the independently reviewed comparison report.
Restart and inspect /health. Require `ml_classifier: true`, the matching
`risk_model.sha256`, `split_id: risk-families-v1` and `probe_passed: true`.
The loader verifies the digest, layout, finite coefficients and live encoder
probabilities (absolute tolerance 1e-4). A failed check disables ML and leaves
the fallback path active. Unset the variable and restart to return to the
existing bundled pickle. The legacy path reports its hash and no probe success.
Only trusted application pickles belong in that path. The checked-in model
and a local parity test do not establish the live service version.

## Legal domain transfer experiment

[Legal model comparison](../data/models/legal_comparison.json) evaluates
[BGE Small tuned on US Code](https://huggingface.co/ArchitRastogi/BGE-Small-LegalEmbeddings-USCode/tree/aa18202f36552b597cb58580e5523d6579be9ed3)
on the same development rows. The optional local experiment has no CI job.
Provide a local checkout at that revision with config, tokenizer and
model.safetensors. The script checks the model digest, uses the built-in BERT
implementation and reads local weights only.

```sh
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 python -m scripts.risk_legal /path/to/bge-legal /tmp/new-legal-run --fine-tune
```

The frozen encoder uses normalized CLS vectors and the same calibrated logistic
regression procedure as MiniLM. The optional supervised experiment updates the
last transformer block and a 20-output linear head for three epochs on the 483
training rows. It uses AdamW at 0.0001 and 0.001 respectively, batches of 16,
and inverse square-root class frequencies for each four-way cross-entropy.
Training follows a fixed schedule for seeds 42, 43 and 44. No development
score controls stopping. Each run saves the final block and head as a separate
safetensors delta against the pinned encoder. The report lists the hashes.
Head weights reshape to five rows in CATEGORIES order and four columns in
LABELS order from backend/services/risk_release.py. Softmax probabilities
are uncalibrated, so threshold results need particular caution. This experiment
changes both the model and the training procedure. It cannot isolate the
effect of the source legal corpus.

| Legal BGE | Detection F1, argmax | Detection F1, threshold | Threshold F1, equal family weight | Severity macro F1 | Risk Brier ↓ | Top-label ECE ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Frozen | 0.594 | 0.674 | 0.687 | 0.406 | 0.054 | 0.107 |
| 42 | 0.825 | 0.787 | 0.751 | 0.426 | 0.056 | 0.131 |
| 43 | 0.766 | 0.806 | 0.798 | 0.402 | 0.060 | 0.142 |
| 44 | 0.810 | 0.803 | 0.782 | 0.440 | 0.062 | 0.119 |
| Mean across 3 tuned seeds | 0.800 | 0.799 | 0.777 | 0.423 | 0.059 | 0.131 |
