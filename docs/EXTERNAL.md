# Independent retrieval labels and a prospective risk evaluation

## Contract drafting search

The per-query rankings in the private evidence archive use
[ACORD from The Atticus Project](https://huggingface.co/datasets/theatticusproject/acord/tree/7ba1c6f2e0baaa32e78c78c2b02e9c57b102af4e)
(CC BY 4.0). The BEIR release maps ratings to 0–4. We used 61,988 explicit
judgments across all 57 test queries. No judgments were used to fit a model.
For each query, ranking is **restricted to its judged candidate pool**.
Lexical IDF and MiniLM embeddings use all 3,931 documents. Test set sizes and
the definition of relevance matter when comparing with other work.

| Method | nDCG@10 | Recall@10 | p95 ms |
|---|---:|---:|---:|
| TF-IDF (word unigrams and bigrams) | .357 | .175 | 3.6 |
| BM25 | .383 | .183 | 1.8 |
| MiniLM cosine | .464 | .255 | 24.5 |
| BM25 and MiniLM reciprocal rank fusion | .485 | .251 | 26.2 |
| Cross-encoder on first 20 fusion hits | .519 | .268 | 1657 |

The final step gained .054 nDCG@10 over dense search. A paired bootstrap of
57 queries (2,000 draws, seed 42) gives a descriptive 95% interval of
[.015, .094]. Related queries need not be independent. The extra latency
makes this a candidate for offline review. No production retrieval change
is enabled. This is a query-to-clause study, separate from the ungraded
clause-to-clause EDGAR pilot and from risk prediction.

Scores average over queries with exponential gain and any grade above zero
relevant for recall. Query timing includes encoding and ranking after corpus
preparation on a shared CPU. The reranker timing includes fusion and scoring.
Timers are diagnostic and vary across hosts. RRF uses k=60, BM25 uses k1=1.2
and b=.75. Cross-encoder input is truncated to 256 tokens. See
[the evaluation script](../scripts/acord_benchmark.py) for revision pins.
We used the pinned safetensors locally, sentence-transformers 5.2.0,
transformers 4.57.3, scikit-learn 1.8.0 and CPU torch 2.7.1.
The released archive SHA-256 is
`c9e851456a14aed161033b856e9f40f3cc9f46cf7282c2007b143420e93a65c3`.

```sh
python -m scripts.acord_benchmark 'ACORD Dataset & ReadMe.zip' new-ranking-report.json
```

## External risk study awaiting labels

Use [CUAD v1, The Atticus Project](https://huggingface.co/datasets/theatticusproject/cuad/tree/a3c393f5d103fd0c516374e4fdff676c8176dcb1)
(CC BY 4.0, Hendrycks et al., 2021). The input is CUAD_v1/CUAD_v1.json
with SHA-256 `ed0b77d85bdf4014d7495800e8e4a70565b48ee6f8a2e5dca9cf8655dbf10eae`.
The script samples five spans per contract across 100 distinct titles, with
different CUAD topics in a contract. It filters exact normalized matches
against the development risk rows, extraction examples and previously chosen
spans. CUAD supplies text spans, **not** the five risk/severity labels.
Before calling this a final test, review sources for related templates,
agreements already used in development and inadequate context. The sample
overrepresents tagged clauses. It cannot estimate prevalence in full contracts.

```sh
python -m scripts.contract_review CUAD_v1.json blank.json
python -m scripts.freeze_contracts blank.json 62d22dd7f766a1cc4ddd3d064ca52f431846ec51f292658c5898b3099b27a47c frozen.json
```

The prepared packet ID is
`e0297e520fb02afd14e698c87ef3cae06aa504d20f71bda1523c222ff8a7feb3`.
Install the private grouped_release.json in data/models before freezing. If you train your own release, substitute its verified hash. The coordinator should retain the frozen predictions offline. The first
export before any reviews has SHA-256
`75b01d1bd448dfc4ed702841fc5d62405ba0ab75819480d32d453af31a778c06`.
Hardware can affect the lowest digits. This evaluates the grouped MiniLM
classifier at the pre-existing 0.55 threshold, excluding the API's additional
rules, segmentation and semantic matching.

Give only the blank packet to two independent authorized reviewers. First
agree on whose contractual interests to evaluate and calibrate the rubric on
a separate practice set. For each category, label None for no supported risk,
Low for limited exposure, Medium for a material but bounded concern and High
for severe or uncapped exposure. Record uncertainty separately and obtain
context before assigning a grade. Never infer None from missing context.
Use different reviewer IDs. The software cannot establish independence or
expertise. Preserve the original exports, order and file hashes.

```sh
python -m scripts.contract_review CUAD_v1.json stage.json --reviews a.json b.json
# If stage.json contains items, a third reader fills its grades without seeing the other votes.
python -m scripts.contract_review CUAD_v1.json final.json --reviews a.json b.json --resolution third.json
python -m scripts.contract_review CUAD_v1.json metrics.json --reviews a.json b.json --resolution third.json --predictions frozen.json
```

Omit --resolution if all fields agree. The output reports agreement by
category and preserves agreed fields. Disputed fields use the third review.
Publish denominators, missing category support, disagreement and exclusions.
Never reuse this sample for threshold tuning.

## Substantive edit review

For authorized proposed edits, prepare a JSON list with contract_id, text
and suggestion. Use the same commands with --edits and the file in place
of CUAD_v1.json. Omit the freeze and prediction steps. Two reviewers label
missed exceptions, material obligation changes and unsupported suggestions
yes/no separately, with the same blinded dispute process. Inspect the
original contract for context. No external edit ratings have been collected.
