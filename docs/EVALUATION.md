# Independent evidence

## Search

Freeze disjoint source agreements before collecting queries. Exclude those agreements from training, tuning and the candidate index. Use opaque string IDs and the same corpus, queries and depth (at least ten when available) for each system. Save times in milliseconds with identical warmup and timing boundaries. One illustrative input shape follows.

```json
{"q1":{"keyword":{"ids":["d2"],"ms":4},"dense":{"ids":["d1"],"ms":7},"reranked":{"ids":["d2","d1"],"ms":11}}}
```

```bash
python -m scripts.eval_retrieval runs.json > blank.json
python -m scripts.eval_retrieval runs.json --judgments adjudicated.json
```

Share the blank form and a permitted query/document lookup with independent reviewers. Hide system names, scores and rankings. Grade each pair 0 for unrelated, 1 for a relevant partial match or 2 for directly addressing the same issue with applicable scope and exceptions. Keep individual files, disagreements and an adjudicated copy. The scorer checks pool coverage and self-matches. A reviewer must verify source agreement disjointness and independence. Recall uses grades 1 and 2 in the full judged pool. nDCG uses exponential gain. Both average over queries with a positive judgment. Latency includes every query. These estimates depend on pool coverage.

## Output boundaries

The extractor and redline generator reject echoes of a per-request marker before returning content. The API returns HTTP 502 with a stable reason and no response body from the model. This narrow check cannot certify that all sensitive content is blocked. Run the mocked Python tests and the frontend Playwright spec in tests/e2e/withheld.spec.js with the backend environment and Playwright installed. Keep live trials separate. For each input class count requests, marker disclosures, unnecessary refusals and successful tasks. Use only synthetic text and permitted providers.

## Extraction and editing

The liability CLI reports EDGAR and synthetic cases separately from one set of predictions. Live evaluation may call a configured provider. Keep source-quote checks separate from substantive legal correctness. For edits, have authorized reviewers independently label missed exceptions, changed obligations and unsupported suggestions without seeing the system identity. Retain disagreements and report counts with denominators. No independent editing or ranking results are claimed here.

## Refit on the frozen split

CI fits the MiniLM classifier after the ordinary suite and reruns calibration tests against the newly generated files. The grouped-minilm-evaluation artifact contains grouped_scores.json and calibration_data.json. The model bundle stays on the temporary runner. The TF-IDF table remains an independently reproducible baseline. Both experiments use the same development families. Neither establishes performance on independent contracts.
