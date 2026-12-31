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

CI fits the MiniLM classifier after the ordinary suite and reruns calibration tests against the newly generated files. The grouped-minilm-evaluation artifact contains grouped_scores.json and calibration_data.json. A separate offline benchmark exports the private versioned release, diagnostics and development vector cache. See [model comparisons](RISK_MODELS.md) and [external evaluation](EXTERNAL.md). The TF-IDF table remains an independently reproducible baseline. Both experiments use the same development families. Neither establishes performance on independent contracts.

## Build a blinded retrieval pilot

Run `python -m scripts.retrieval_runs /tmp/alrm-pilot` after installing dependencies. The first five EDGAR agreement IDs in sorted order supply seven queries. The other 35 real clauses supply the index. Synthetic examples are excluded. This small exercise only checks the workflow. For an independent evaluation use `--input clauses.json --hold-out agreement1 agreement2` with approved, previously unseen agreements. Each item needs a unique id, contract_id and text. The supplied corpus must exclude tuning data.

The three rankings use word unigram and bigram TF-IDF, normalized MiniLM cosine, and reciprocal rank fusion with constant 60. The third comparator is experimental. Timing includes query encoding and ranking after index creation. Keep the rankings and agreement identifiers with the coordinator. Use the separate blinded form for grading. The development pilot has no independent relevance scores.

## Mocked response matrix

Run `python -m pytest tests/test_output_boundary.py -s` for the normal edit, malformed output, marker echoes in both stages and an invented source quote. A malformed response returns the existing empty-edit fallback. An ungrounded source quote is withheld. An exact source match does not establish that a proposed edit preserves the contract's obligations.

## Collect independent relevance grades

Download the `blinded-review` and `retrieval-pilot` artifacts from **the same run**. Keep the unzipped pilot directory for scoring. Share only the HTML file with two authorized reviewers. For a local pilot you can generate the form yourself.

```sh
python -m scripts.review_packet /tmp/alrm-pilot review.html
```

Each reviewer opens their own copy offline, grades the shuffled candidates independently and exports a completed JSON file. Save progress downloads a partial file that Load progress can reopen. Grade 0 means unrelated, 1 means relevant with a material difference and 2 means a direct match. Reviewers should consider scope, parties and exceptions. Source text remains visible, so use approved clauses only.

Keep the original exports separately. Run the comparison with the directory containing runs.json and text.json.

```sh
python -m scripts.review_packet /tmp/alrm-pilot comparison --reviews first.json second.json
```

Full agreement writes `comparison.json`. Otherwise a third reviewer sees only disputed pairs in `comparison.html`, without either grade. Have them export their completed review as `resolution.json` and run

```sh
python -m scripts.review_packet /tmp/alrm-pilot final --reviews first.json second.json --resolution resolution.json
```

The report gives the original agreement rate, dispute count, reconciled labels and retrieval metrics. Existing files are never overwritten. The script checks packet identity and completeness. The coordinator must establish reviewer independence and keep a record of who reviewed which packet. These grades measure perceived relevance within the pool. They do not establish legal correctness or corpus-wide recall.
