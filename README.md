# ALRM — Automated Legal Risk Monitor

ML-based risk classification across 5 categories, structured extraction from 6 clause types with per-field F1 evaluation, pgvector market benchmarking against 116 real SEC EDGAR contracts, and grounded redline generation where every suggestion cites specific market statistics from actual filings.

**[Live demo →](https://legal-risk-mapper.vercel.app)**

What separates ALRM from a typical contract analysis project: the risk classifier is a trained ensemble of 5 independent LogisticRegression models over sentence embeddings — not API calls to a general-purpose LLM. The EDGAR corpus is 18,001 clause chunks scraped directly from SEC EX-10 exhibits, not synthetic data. Governing law, termination and liability have labeled extraction sets. And redline suggestions are constrained to cite specific market statistics ("73% of similar contracts include X") derived from structured extractions over the corpus, not LLM legal opinion.

---

## Architecture

```
Input text / PDF upload
        │
        ▼
┌───────────────────────────────────┐
│   spaCy clause segmentation       │  [traditional NLP]
│   en_core_web_sm sentencizer      │
└───────────────┬───────────────────┘
                │
        ┌───────┴────────┐
        │                │
        ▼                ▼
┌──────────────┐  ┌──────────────────────────────────────┐
│ ML Risk      │  │ LLM Structured Extraction             │
│ Classifier   │  │ Groq openai/gpt-oss-120b              │
│ [ML]         │  │ 6 Pydantic schemas w/ source_text     │
│              │  │ [LLM]                                 │
│ 5 independent│  └──────────────────┬─────────────────── ┘
│ LR models    │                     │
│ MiniLM-L6-v2 │          ┌──────────┴──────────┐
│ embeddings   │          │                     │
│ [ML]         │          ▼                     ▼
└──────┬───────┘  ┌──────────────────┐  ┌──────────────────┐
       │          │ pgvector RAG     │  │ Redline          │
       │          │ Benchmarking     │  │ Generation       │
       │          │                  │  │                  │
       │          │ MiniLM cosine    │  │ Groq LLM with    │
       │          │ search over      │  │ market context   │
       │          │ 18,001 chunks    │  │ injected into    │
       │          │ [ML + DB]        │  │ prompt           │
       │          │                  │  │ [LLM]            │
       │          │ Field distrib.   │  │                  │
       │          │ percentile rank  │  │ Every suggestion │
       │          │ 5 cited examples │  │ cites a specific │
       │          └──────────────────┘  │ market stat      │
       │                                └──────────────────┘
       ▼
Risk results:
category, severity,
flagged snippet,
confidence score
```

**Pipeline 1 — Risk Classification.** Five independent four-class logistic regressions predict severity per category. A semantic similarity layer runs in parallel using cosine distance against 30 auto-generated canonical clause embeddings (cluster centroids from training data). When both layers flag the same clause for the same category, they merge into a single boosted-confidence result. Graceful degradation: if the pkl file is missing, the system falls back to regex rules; if sentence-transformers fails to load, the semantic layer is silently disabled.

**Pipeline 2 — Structured Extraction.** Each of the 6 clause types has a dedicated Pydantic schema with every factual field accompanied by a `source_text` field requiring a verbatim quote. This is not optional — it is enforced in the prompt as a critical rule and validated at the schema level. Groq's openai/gpt-oss-120b handles inference because the 8B model produces meaningful false positives on fields like `is_mutual` and `has_pre_existing_ip_carveout` where context sensitivity matters. The LLM router uses Groq when `GROQ_API_KEY` is set and falls back to local Ollama otherwise — same prompts and schemas on both. The Groq model is selected by `LRM_GROQ_MODEL` (default `openai/gpt-oss-120b`, OpenAI's open-weights model served by Groq).

**Pipeline 3 — Benchmarking.** pgvector over Pinecone because the structured extraction data already lives in Supabase — co-locating the vector index with the relational data eliminates a service dependency and enables joining on extraction results in a single query. The `match_clauses()` Postgres RPC function handles cosine similarity over 18,001 384-dim vectors using IVFFlat. Percentile calculation: for a boolean field with 73% market prevalence, a user clause that has the feature is at the 73rd percentile; one that lacks it is at the 27th percentile.

**Pipeline 4 — Redline Generation.** The prompt receives a formatted market context block containing field distributions, user percentile rankings, and 3 cited examples with their extracted fields. The LLM is explicitly constrained: every suggestion must cite a specific market statistic, `original_text` must be an exact quote from the clause, `proposed_text` must be a concrete replacement. This constraint exists because "you should consider adding X" is not useful to a lawyer. "X appears in 81% of similar contracts; your clause lacks it" is.

---

## Evaluation Results

[Grouped model comparisons and release checks](docs/RISK_MODELS.md) cover
lexical, hybrid, MiniLM and legal-domain models. [External evaluation](docs/EXTERNAL.md)
includes ACORD rankings and a blinded 500-clause risk study awaiting grades.
The versioned grouped head is opt-in by digest. Its high-severity rule fallback
applies only to missing clause/category pairs in the combined analyzer.
Classifier scores below exclude those rules.

### Risk classification on generated and seed clauses

<!-- risk-report -->

**all-MiniLM-L6-v2 + calibrated logistic regression** · `risk-families-v1` · 483 training rows · 134 held-out rows from 30 families

| Category | Risk positives | Detection P | R | F1 | Severity macro P | R | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Compliance Risk | 17 | 0.857 | 0.706 | 0.774 | 0.323 | 0.339 | 0.331 |
| Liability Risk | 21 | 1.000 | 1.000 | 1.000 | 0.422 | 0.500 | 0.454 |
| Privacy/Data Risk | 18 | 1.000 | 0.778 | 0.875 | 0.617 | 0.667 | 0.612 |
| Financial Risk | 33 | 1.000 | 0.879 | 0.935 | 0.365 | 0.518 | 0.395 |
| Contractual Ambiguity | 16 | 1.000 | 0.188 | 0.316 | 0.475 | 0.400 | 0.424 |

**TF-IDF + logistic regression** · `risk-families-v1` · 483 training rows · 134 held-out rows from 30 families

| Category | Risk positives | Detection P | R | F1 | Severity macro P | R | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Compliance Risk | 17 | 1.000 | 0.706 | 0.828 | 0.601 | 0.594 | 0.535 |
| Liability Risk | 21 | 1.000 | 0.524 | 0.688 | 0.480 | 0.500 | 0.489 |
| Privacy/Data Risk | 18 | 1.000 | 0.667 | 0.800 | 0.404 | 0.375 | 0.387 |
| Financial Risk | 33 | 1.000 | 0.030 | 0.059 | 0.190 | 0.250 | 0.216 |
| Contractual Ambiguity | 16 | 1.000 | 0.688 | 0.815 | 0.353 | 0.500 | 0.401 |

<!-- /risk-report -->

Both experiments measure detection of any risk in each category and severity across None, Low, Medium and High. The [MiniLM refit](frontend-react/src/grouped_scores.json) and [TF-IDF baseline](frontend-react/src/risk_report.json) include per-severity support, precision, recall and F1. These are row-weighted estimates on a small synthetic and seed dataset. The [MiniLM training run](https://github.com/SriniV-1/ALRM/actions/runs/52912359123) used a temporary model. That run discarded the weights. A separate verified refit is available as an opt-in release. Independent contract performance remains unknown.

| Evaluation | Evidence |
|---|---|
| Legacy seed-42 row holdout | 56 of 124 test rows matched training text across 47 distinct strings. The historical detection score is withdrawn. |
| Grouped development holdout | Zero shared strings and zero shared families. Three grouped inner folds select regularization and supply out-of-fold calibration predictions. |
| Independent contracts | Pending. Reserve separately labeled agreements by source before any final evaluation. |

Run `python -m scripts.risk_split` to verify the [frozen manifest](data/training/risk_split_v1.json), then `python -m scripts.risk_report` to refresh the offline baseline and both tables. To replace the refit results, run `python -m scripts.train_risk_classifier` in a disposable checkout, review `data/models/grouped_scores.json`, copy it into `frontend-react/src/` and regenerate the tables. The generator replays all 617 rows using the original 37 seeds. Family IDs come from generator parent positions plus reviewed seed and paraphrase links in `scripts/risk_split.py`. Exact matches merge across sources. The generator order is part of the split version. Review changes and freeze a new version before tuning. Similar wording outside these families can remain.

### Extraction — hand-labeled evaluation sets (`data/eval/`)

| Clause Type     | Core Field F1 | Success Rate | Avg Grounding Score | Eval Examples |
|-----------------|:-------------:|:------------:|:-------------------:|:-------------:|
| Governing Law   | 0.971         | 100%         | 1.000               | 35            |
| Termination     | 0.881         | 94.3%        | 0.973               | 35            |
| Liability       | 0.762         | 97.6%        | 0.975               | 42*           |

\* The liability set was expanded from 42 to 86 examples after these numbers were recorded; re-run `python -m backend.extraction.eval liability` to refresh them. Payment, IP, and Confidentiality extraction run in production but **do not yet have labeled evaluation sets** — no F1 is claimed for them.

Grounding score measures the fraction of extracted field values where the accompanying `source_text` is a verified substring of the input clause. A grounding score below 1.0 indicates fields where the model generated a source quote that drifts from the exact contract language.

### Retrieval — pgvector over 18,001 chunks from 116 contracts

Historical retrieval scores used similarity and extraction availability as proxies for relevance. Independent grading of the EDGAR pilot remains open. On the separate ACORD judged pools, cross-encoder reranking reached .519 nDCG@10 versus .464 for dense search.

All evaluation code is in `scripts/` and labeled datasets are in `data/eval/`. To regenerate:

```bash
python -m backend.extraction.eval liability        # or: termination | governing_law
python -m scripts.eval_retrieval --help  # see docs/EVALUATION.md for blinded judgments
python -m scripts.risk_report
```

---

## Data Pipeline

The EDGAR corpus was built in three stages. First, SEC EDGAR's full-text search API (`efts.sec.gov/LATEST/search-index`) was queried for EX-10 exhibit filings containing MSA-related terms across 2018–2023. EX-10 exhibits are material contracts that public companies are required to file; they include SaaS MSAs, software license agreements, and professional services contracts. 116 contracts passed content verification (minimum MSA content, successfully downloaded, adequate length).

Each contract was chunked at section boundaries using a regex pattern that detects numbered headings (`1.`, `1.1`, `ARTICLE I`) and all-caps section titles. Within sections, long paragraphs were sub-split to stay within 1,500 characters. Each chunk was classified into one of 6 target categories using keyword-density heuristics — this is a fast pre-filter, not the final extraction. Chunks classified as `other` remain in the database but are excluded from typed retrieval queries.

Embeddings were generated using `all-MiniLM-L6-v2` (384-dim) in batches of 64, matching the embedding model used across the ML classifier and semantic analysis layer for a consistent vector space. Vectors are stored in Supabase using the pgvector extension.

The Supabase schema has three tables: `contracts` (id, company, form_type, filed_date, accession, exhibit_url), `clause_chunks` (id, contract_id, chunk_index, text, section_header, clause_type, embedding vector(384)), and `structured_extractions` (chunk_id, clause_type, extracted_data jsonb, model_used). The pgvector index uses IVFFlat with cosine distance.

**Current extraction coverage:**

| Clause Type     | Chunks | Extracted | Coverage |
|-----------------|-------:|----------:|:--------:|
| Governing Law   | 874    | 708       | 81.0%    |
| Termination     | 1,434  | 983       | 68.5%    |
| Liability       | 1,999  | 981       | 49.1%    |
| Confidentiality | 2,423  | 990       | 40.9%    |
| IP              | 656    | 18        | 2.7%     |
| Payment         | 2,156  | 15        | 0.7%     |

(Live numbers from `GET /corpus/stats`, 2026-09-12. The endpoint is the source of truth; this table drifts.)

---

## Tech Stack

| Layer           | Technology                                                                                          |
|-----------------|-----------------------------------------------------------------------------------------------------|
| Backend         | FastAPI, Gunicorn + Uvicorn workers, slowapi rate limiting, structlog + trace IDs                   |
| ML Classifier   | sklearn LogisticRegression (5 independent models), sentence-transformers all-MiniLM-L6-v2 (384-dim) |
| LLM Inference   | Groq API, openai/gpt-oss-120b (extraction + redlines)                                               |
| Database        | Supabase PostgreSQL + pgvector, IVFFlat index                                                       |
| NLP             | spaCy en_core_web_sm (clause segmentation), MiniLM-L6-v2 (embeddings)                              |
| PDF Extraction  | PyMuPDF; Tesseract OCR fallback (pdf2image + pytesseract) for scanned PDFs                          |
| Frontend        | React 18 + Vite (`frontend-react/`), custom CSS editorial design system, React Router, Vercel      |
| Deployment      | Docker on Hugging Face Spaces (backend, free CPU tier) via `deploy/push-hf.sh`; Vercel (frontend)   |
| CI              | GitHub Actions, pytest on push and PR                                                               |
| Auth            | JWT (HS256) with free/pro/admin roles; public routes accept anonymous unless `LRM_REQUIRE_AUTH=1`  |
| Observability   | `/metrics` (Prometheus), `/ready` deep checks, circuit breaker on Groq, in-memory LRU+TTL cache      |

---

## API Reference

Auth column: **public** = anonymous allowed by default, JWT required when `LRM_REQUIRE_AUTH=1`; **pro** = same, but a supplied token must carry role ≥ pro; **admin** = always requires an admin JWT.

| Method | Path              | Auth   | Rate Limit | Description                                      |
|--------|-------------------|--------|:----------:|--------------------------------------------------|
| GET    | `/health`         | none   | —          | Liveness + which layers are live (`ml_classifier`, `groq_model`) |
| GET    | `/ready`          | none   | —          | Deep readiness: semantic, spaCy, classifier, Supabase |
| GET    | `/metrics`        | none   | —          | Prometheus exposition                            |
| GET    | `/warmup`         | none   | —          | Idempotent model preload (cold starts)           |
| GET    | `/limits`         | none   | —          | Per-pipeline input word caps + tier quota        |
| GET    | `/corpus/stats`   | none   | —          | Live extraction coverage per clause type         |
| POST   | `/auth/register`  | none   | —          | Create an account (in-memory user store)         |
| POST   | `/auth/login`     | none   | —          | Get a JWT                                        |
| POST   | `/auth/refresh`   | token  | —          | Refresh a JWT                                    |
| POST   | `/analyze`        | public | 30/min     | ML risk classification of raw text (≤50,000 words) |
| POST   | `/analyze/upload` | public | 10/min     | Upload and analyze .pdf/.txt/.md (≤10 MB, OCR fallback) |
| POST   | `/extract`        | none   | 30/min     | Extract raw text from an uploaded file           |
| POST   | `/compare`        | public | —          | Side-by-side risk comparison of several contracts |
| POST   | `/benchmark`      | pro    | 10/min     | RAG benchmarking against EDGAR corpus (≤3,000 words) |
| POST   | `/redline`        | pro    | 10/min     | Benchmark then generate grounded redlines (≤3,000 words) |
| POST   | `/cache/clear`    | admin  | —          | Evict the analysis cache                         |

Live health check: `https://sriniv-1-legal-risk-mapper.hf.space/health`

Swagger docs at `/docs` when running locally.

---

## Key Technical Decisions

**Five category models.** Each predicts None, Low, Medium or High. Separate models allow regularization to vary across risk categories while keeping the same family boundaries for all five tasks.

**Source-text grounding on every extracted field.** Every boolean field in the 6 Pydantic schemas has a companion `source_text` field. The extraction prompt enforces this as a critical rule, and the historical evaluation reports grounding for the three labeled clause types. Legal professionals do not act on ungrounded output — a claim that a contract "has_carve_outs: true" is only useful if it cites the exact contract language that supports the claim.

**pgvector over a dedicated vector database.** The structured extraction data already lives in Supabase. Co-locating the vector index eliminates an additional service dependency, allows SQL joins between similarity search results and `structured_extractions` in a single Postgres RPC call, and avoids paying for a separate managed vector store. At 18,001 384-dim vectors, IVFFlat performs adequately with 0.243s average query latency.

**Groq-hosted gpt-oss-120b over local Ollama 8B for user-facing inference.** The 8B model produces measurable false positives on context-sensitive fields (`is_mutual`, `has_pre_existing_ip_carveout`, `has_residuals_clause`) that show up as extraction errors against the eval sets. Groq's free tier has no GPU requirement and handles portfolio-level traffic. The Groq → Ollama fallback means the code works with or without a cloud key. (Groq retired its Llama 3.3 line in 2026; `LRM_GROQ_MODEL` exists so the next retirement is a config change, not a code change.)

**Market-grounded redlines over pure LLM legal knowledge.** The redline generator receives a structured prompt block containing field distributions from real EDGAR filings and user percentile rankings, and is explicitly constrained to cite specific statistics in every suggestion. This is more persuasive to a transactional lawyer than LLM opinion, and it is verifiable — the cited statistic traces back to real SEC filings linked in the UI.

---

## Limitations and Future Work

**Current limitations:**

The corpus extraction coverage is uneven across clause types. Governing law (81%), liability (49%) and confidentiality (41%) have substantial structured extraction data; the termination counts differ between historical snapshots. IP and payment have under 3% coverage. Benchmarking results for low-coverage types return smaller market samples and less reliable distributions than governing law and liability.

The corpus was extracted with Ollama 8B locally; user clauses are extracted with Groq 70B. These models have different extraction tendencies, which causes occasional cross-model inconsistencies where a field appears in the user extraction but rarely in the corpus extractions. The correct fix is to re-extract the corpus with the same model used at inference time.

Historical liability extraction F1 on 42 examples was 0.762 — the lowest category and the one with the most legal consequence. The weak fields are `consequential_excluded` (0.762 in the per-field breakdown) and `is_mutual` (which requires understanding whether both parties are subject to the same limitations). Both need more labeled examples and prompt iteration.

ALRM is English-only and US law only. Scanned PDFs go through a Tesseract OCR fallback, which is slower and less accurate than native text extraction. The free HF Spaces tier may sleep after inactivity; the frontend calls `/warmup` on open to overlap the 10–30s model load with the user pasting text. Groq's free tier is the binding constraint on the LLM routes (8,000 tokens/minute, ~1,000 requests/day), which is why benchmarking and redlines cap input at 3,000 words.

**Planned improvements:**

Iterate on the liability extraction prompt to target 0.85+ F1 on the expanded 86-example set. Build labeled eval sets for payment, IP, and confidentiality. Validate calibration with independently labeled contract clauses. Chunk long documents by section instead of rejecting them at the word cap. Expand beyond SaaS MSAs to NDAs, employment agreements, and vendor contracts.

---

## Local Development

**Prerequisites:** Python 3.12+, a Supabase project with pgvector enabled, and a Groq API key (free at console.groq.com, no credit card).

```bash
git clone https://github.com/SriniV-1/legal-risk-mapper.git
cd legal-risk-mapper

pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

**Environment variables:**

| Variable                | Required | Purpose                                                                                  |
|-------------------------|:--------:|------------------------------------------------------------------------------------------|
| `SUPABASE_URL`          | Yes      | Supabase project URL                                                                     |
| `SUPABASE_KEY`          | Yes      | Supabase service-role key                                                                |
| `GROQ_API_KEY`          | Yes      | Groq API key for extraction and redlines                                                 |
| `LRM_GROQ_MODEL`        | No       | Groq model id (default `openai/gpt-oss-120b`)                                            |
| `LRM_EXTRACTION_MODEL`  | No       | Local **Ollama** tag used when no Groq key is set (default `llama3.1:8b`)                |
| `LRM_REQUIRE_AUTH`      | No       | `1` makes public routes require a JWT (default off — anonymous allowed)                  |
| `JWT_SECRET`            | If auth  | HS256 signing secret; required when auth is on or `/auth/*` is used                      |
| `CORS_ORIGINS`          | No       | Comma-separated allowed origins (default `http://localhost:5173,http://localhost:3000`)  |

```bash
cp .env.example .env
# Edit .env with your credentials

# Start backend
set -a; source .env; set +a
python -m uvicorn backend.main:app --reload
```

Start the frontend dev server:

```bash
cd frontend-react && npm install && npm run dev
```

The app will be available at `http://localhost:5173`. Set `VITE_API_BASE_URL` in `frontend-react/.env` to point at your backend (see `.env.example`).

**Run tests:**

```bash
python -m pytest tests/ -v
```

The test suite covers API integration, auth/JWT/roles, input limits, upload security (magic bytes, size caps), prompt-injection defenses, OCR fallback, circuit breaker, cache, metrics, calibration, ablation, comparison, schema validation, risk quality. Tests stub Supabase and do not require a live database.

**Run extraction eval:**

```bash
python -m backend.extraction.eval liability
python -m backend.extraction.eval termination
python -m backend.extraction.eval governing_law
```

Only these three clause types have labeled sets; the CLI has no eval for payment, confidentiality, or IP yet.

---

## Project Structure

```
legal-risk-mapper/
├── backend/
│   ├── main.py                      # FastAPI app — core routes, lifespan warmup, rate limits, CORS
│   ├── auth/                        # JWT (HS256) auth: users, tokens, role hierarchy, LRM_REQUIRE_AUTH
│   ├── routers/                     # auth_router (/auth/*), compare_router (/compare), metrics_router (/metrics)
│   ├── middleware/trace.py          # request trace IDs (structlog)
│   ├── corpus/                      # EDGAR data pipeline (one-time collection)
│   │   ├── edgar_scraper.py         # EFTS search + EX-10 exhibit downloader
│   │   ├── chunker.py               # Section-boundary chunking + keyword-density classifier
│   │   ├── embedder.py              # MiniLM-L6-v2 batch encoder (batch size 64)
│   │   ├── db.py                    # Supabase client — CRUD + pgvector RPC wrapper
│   │   └── retrieval.py             # Cosine similarity search with clause type filter
│   ├── extraction/                  # LLM structured extraction
│   │   ├── schemas.py               # 6 Pydantic models — all fields grounded with source_text
│   │   ├── extractor.py             # LLM router (Groq → Ollama) + per-type prompts
│   │   └── eval.py                  # Field-level precision/recall/F1 harness
│   ├── benchmarking/                # RAG market statistics
│   │   ├── aggregator.py            # Field distributions, percentile ranking, per-category registry
│   │   └── benchmarker.py           # Orchestrator: extract → retrieve → join extractions → aggregate
│   ├── redline/                     # Grounded suggestion generation
│   │   ├── generator.py             # Market context formatter + LLM prompt + response parser
│   │   └── schemas.py               # RedlineSuggestion, RedlineResult
│   ├── comparison/comparator.py     # Multi-contract side-by-side risk comparison
│   └── services/                    # ML risk classification engine + platform services
│       ├── risk_analyzer.py         # Full pipeline: segment → classify → semantic → merge → score
│       ├── risk_classifier.py       # Trained model loader + inference (5 LR classifiers)
│       ├── rules_engine.py          # Regex rule layer (fallback when the classifier is unavailable)
│       ├── risk_knowledge_base.py   # 30 canonical clause embeddings (cluster centroids)
│       ├── semantic_analyzer.py     # Cosine similarity layer, spaCy segmentation
│       ├── limits.py                # Input word caps derived from the Groq free-tier token budget
│       ├── ocr.py                   # Tesseract fallback for scanned PDFs
│       ├── cache.py                 # In-memory LRU + TTL cache for /analyze
│       ├── circuit_breaker.py       # Trips on repeated Groq failures; surfaced in /health
│       └── metrics.py               # Prometheus counters/histograms
├── data/
│   ├── eval/                        # Hand-labeled evaluation datasets
│   │   ├── liability_eval.json      # 86 examples with full ground truth
│   │   ├── termination_eval.json    # 35 examples
│   │   └── governing_law_eval.json  # 35 examples
│   └── models/
│       ├── risk_classifier.pkl      # Trained sklearn bundle: 5 LR models + per-category metrics (tracked in git — it must ship)
│       └── canonical_clauses.json   # 30 canonical clause embeddings for semantic layer
├── scripts/                         # One-time training and evaluation scripts
│   ├── run_corpus_pipeline.py       # EDGAR scrape → chunk → embed → store
│   ├── run_batch_extraction.py      # LLM extraction over corpus chunks (resume-safe, per-type)
│   ├── generate_training_data.py    # 617 labeled example generator
│   ├── train_risk_classifier.py     # Train 5 LR classifiers (+ CalibratedClassifierCV) + generate canonicals
│   ├── ablation_study.py            # Layer ablation (regex / ML / semantic / merge)
│   ├── eval_classifier.py           # ML vs regex comparison
│   └── eval_retrieval.py            # pooled recall and nDCG at 10
├── tests/                           # 271 pytest tests, 18 files (see "Run tests")
├── frontend-react/                  # React 18 + Vite frontend (the live one)
│   ├── src/api/client.js            # All API calls
│   ├── src/pages/                   # Landing, AppPage (/app), ComparePage, EvalsPage, ArchitecturePage, OverviewPage
│   ├── src/components/              # InputPanel, ResultsPanel, BenchmarkResults, RedlineResults, ComparisonTable, ContractReader, Dossier, Masthead, Loader, Icon
│   ├── src/constants/limits.js      # Mirrors backend/services/limits.py so the UI and server never disagree
│   ├── src/hooks/                   # useAnalysis, useBenchmark, useFileUpload, useWarmup
│   └── .env.example                 # VITE_API_BASE_URL
├── deploy/
│   ├── DEPLOYMENT.md                # HF Spaces (backend) + Vercel (frontend) walkthrough
│   ├── push-hf.sh                   # Deploys main to the Space with the required README frontmatter
│   ├── hf-frontmatter.md            # The YAML block HF needs at the top of README.md
│   ├── ec2-bootstrap.sh             # Optional EC2 path — not used by the live deployment
│   └── start-app.sh                 # Docker build + run helper for the EC2 path
├── migrations/001_corpus_tables.sql # Supabase schema — contracts, clause_chunks, structured_extractions
├── Dockerfile                       # python:3.12-slim, port 7860 for HF Spaces
├── railway.json                     # Railway config (alternative to HF Spaces, unused)
├── vercel.json                      # Builds frontend-react/ and serves dist/ with SPA rewrite
└── .github/workflows/ci.yml         # pytest on push and PR, Python 3.12
```

---

## Disclaimer

ALRM is a research and portfolio project. It is not a substitute for qualified legal advice. Always consult a licensed attorney for legal decisions.
