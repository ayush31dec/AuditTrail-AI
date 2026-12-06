# AuditTrail-AI: Grounded Document Q&A and Multi-Agent Procurement Audit

A full-stack GenAI application for a fictional manufacturer (*Aldermoor Industries*) that combines two production-style workflows on Google Gemini:

1. **Document Q&A (RAG):** upload PDFs and ask questions. Answers are grounded only in the indexed documents; the system refuses when the evidence is missing.
2. **Multi-agent procurement audit:** a purchase request is reviewed by three tool-using LangChain agents (Risk & Compliance, Tax & Treasury, Financial Control). A CFO synthesis step turns their reports into one audit memo with a decision.

The project goes beyond a demo: one `APP_MODE` switch runs it on a laptop (Chroma) or on GCP (Vertex AI Vector Search, Cloud Run), agents are wrapped in middleware for cost and safety guards, and an evaluation harness with a CI quality gate measures RAG quality (46-question golden set, all thresholds passing).

> All company data is fictional. Audit checks (sanctions, credit score, tax) come from the model's general knowledge, except the FX check, which calls a live rate API. This is not a compliance tool.

## Table of Contents

- [Features](#features)
- [Tech Stack](#tech-stack)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [App Demo](#app-demo)
- [Evaluation Results](#evaluation-results)
- [Contributing](#contributing)
- [License](#license)

## Features

- **Grounded RAG with refusal behaviour.** PDFs are chunked (1000 characters, 100 overlap), embedded and stored; answers cite only retrieved context and say "I do not know" otherwise.
- **Three retrieval strategies, selectable per request:** `similarity`, `multiquery` (query expansion and merge) and `contextual` (LLM compression of retrieved chunks).
- **Multi-agent audit.** Three specialist agents built with LangChain v1 `create_agent`, each with its own tools and prompt, run in sequence. A CFO prompt synthesises the reports into a decision (approved, conditional hold, rejected).
- **Agent middleware.** PII redaction (email, card numbers), model-call and tool-call limits, model and tool retries with backoff, and a custom middleware that logs every tool call with arguments, duration and outcome.
- **Local/cloud parity.** `APP_MODE=local|cloud` swaps the embedding model, vector store, file storage and logging sink; application code does not change.
- **Evaluation pipeline.** Retrieval metrics, an LLM judge for faithfulness, relevance and correctness, refusal accuracy, and a CI gate driven by `evals/thresholds.json`.
- **Delivery.** Multi-stage Docker image (frontend build, then FastAPI serving it on one port) and a GitHub Actions workflow that provisions GCP resources and deploys to Cloud Run.
- **Observability.** Structured JSON logs with structlog; in cloud mode logs are flushed to Cloud Storage.

## Tech Stack

| Layer | Technology |
|---|---|
| Backend | Python 3.12, FastAPI, Uvicorn, Pydantic Settings, structlog |
| LLM orchestration | LangChain v1 (`create_agent`, middleware), LangGraph (engine) |
| Models | Google Gemini via `langchain-google-genai` (chat and embeddings); Vertex AI embeddings in cloud mode |
| Vector store | Chroma on disk (local), Vertex AI Vector Search + Cloud Storage (cloud) |
| Frontend | React 18, Vite, TypeScript, Tailwind CSS, shadcn/ui |
| Evaluation | Custom harness in `evals/` (pytest for offline checks) |
| Packaging and delivery | uv, Docker (multi-stage), GitHub Actions, GCP Cloud Run, Secret Manager |

## Installation

Prerequisites: Python 3.12, Node.js 20+, Git, and a Gemini API key from [AI Studio](https://aistudio.google.com/apikey). Docker is optional. Cloud mode also needs a GCP project with billing enabled.

```bash
git clone https://github.com/ayush31dec/AuditTrail-AI.git
cd AuditTrail-AI
```

### Local mode (`APP_MODE=local`)

No GCP project is needed. Vectors are stored in `.audittrail/chroma` and uploads in `.audittrail/uploads`.

```bash
# 1. Dependencies (uv, or pip as an alternative)
uv sync                                  # or: pip install -r requirements-dev.txt

# 2. Settings
cp .env.example .env                     # set GOOGLE_API_KEY, keep APP_MODE=local

# 3. Backend on http://localhost:8080 (Swagger UI at /docs)
uv run uvicorn api.main:app --app-dir backend --reload --port 8080

# 4. Frontend dev server on http://localhost:3000 (second terminal)
cd frontend && npm install && npm run dev
```

**Docker** (serves the built frontend and API on one port):

```bash
docker build -t audittrail-ai .
docker run -p 8080:8080 --env-file .env -v "$(pwd)/.audittrail:/app/.audittrail" audittrail-ai
# open http://localhost:8080
```

The image does not contain `.env`; settings are passed at run time. The `-v` mount keeps the vector index and uploads across restarts.

### Cloud mode (`APP_MODE=cloud`)

| | Local | Cloud |
|---|---|---|
| Embeddings | `gemini-embedding-001` (Gemini API) | `text-embedding-005` (Vertex AI) |
| Vector store | Chroma on disk | Vertex AI Vector Search |
| Uploaded PDFs | `.audittrail/uploads/` | Cloud Storage bucket |
| Logs | `logs/` | `logs/` plus flush to the bucket on shutdown |
| API key source | `.env` | Secret Manager |

**Deploy with GitHub Actions** ([`.github/workflows/deploy.yml`](.github/workflows/deploy.yml)):

1. Create a GCP project, enable billing, and create a deployer service account with a JSON key (roles: Editor and Project IAM Admin).
2. Add repository secrets: `GCP_PROJECT_ID`, `GCP_CREDENTIALS_JSON` (key file contents) and `GOOGLE_API_KEY`.
3. Push to `main` or run the workflow manually. It enables the required APIs, creates the buckets, provisions the Vector Search index and endpoint, stores the API key in Secret Manager, builds and pushes the image, and deploys to Cloud Run (public, max 3 instances). The workflow prints the service URL.

The first run takes roughly 30 to 45 minutes because of Vector Search index creation; later runs take a few minutes. Vector Search endpoints are billed while deployed, so tear them down when not in use.

**Run cloud mode from a laptop** by setting these in `.env` (see [`.env.example`](.env.example)):

| Setting | Purpose |
|---|---|
| `APP_MODE=cloud` | Select cloud backends |
| `GOOGLE_API_KEY` | Gemini key |
| `GCP_PROJECT_ID`, `GCP_REGION` | Project and region |
| `GCP_SERVICE_ACCOUNT_PATH` | Service-account key for Vertex AI and Cloud Storage |
| `GCS_BUCKET_NAME`, `GCS_PREFIX` | Upload bucket and prefix |
| `VECTOR_SEARCH_INDEX_ID`, `VECTOR_SEARCH_INDEX_ENDPOINT_ID` | Printed by the provisioning step |

Optional tuning: `VERTEX_LLM_MODEL_NAME` (default `gemini-3.8-flash`), `LLM_TEMPERATURE`, `AGENT_MAX_MODEL_CALLS`, `AGENT_MAX_TOOL_CALLS`, `AGENT_MAX_RETRIES`.

Credential files (`.env`, service-account keys) are git-ignored and must never be committed or baked into a pushed image.

## Usage

### Web UI

Four tabs: **Index Documents** (upload PDFs), **RAG Q&A** (choose a retrieval strategy and ask), **Procurement Audit** (run the agents on a purchase request) and **System Status** (mode, models, vector store).

### API

Base path `/api`. Interactive docs at `http://localhost:8080/docs`.

```bash
# Health and runtime configuration
curl localhost:8080/api/health
curl localhost:8080/api/status

# Upload and index PDFs
curl -F "files=@sample_docs/aldermoor_master_supply_agreement_voltane.pdf" \
     -F "files=@sample_docs/eu_tariff_schedule_excerpt.pdf" \
     localhost:8080/api/rag/upload

# Ask a question (retriever_type: similarity | multiquery | contextual)
curl -X POST localhost:8080/api/rag/ask -H "Content-Type: application/json" \
  -d '{"query": "What EU customs duty applies to PLC controllers imported from Japan?", "retriever_type": "similarity"}'

# Run the multi-agent audit (returns risk_result, tax_result, control_result, cfo_memo)
curl -X POST localhost:8080/api/agent/audit -H "Content-Type: application/json" \
  -d '{"request_text": "Purchase of 200 PLC controllers from Takumi Controls Europe B.V. (Netherlands). Total 480,000 EUR. Origin JP, destination DE. FX rate quoted: 1 EUR = 163.5 JPY."}'
```

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health`, `/api/status` | Liveness, mode, models, storage |
| POST | `/api/rag/upload` | Upload and index PDFs |
| GET | `/api/rag/uploads` | Upload history for the session |
| POST | `/api/rag/ingest` | Index documents already in storage |
| POST | `/api/rag/ask` | Grounded answer |
| POST | `/api/agent/audit` | Three-agent audit and CFO memo |

Sample questions: *FY2024 revenue* (about EUR 2.84 billion), *payment terms for servo motor suppliers*, *depreciation of filling line equipment*. Ask something outside the documents to see the refusal behaviour.

### Evaluation and checks

```bash
uv run python evals/run_eval.py              # full run (needs GOOGLE_API_KEY)
uv run python evals/run_eval.py --limit 5    # smoke run
uv run python evals/run_eval.py --offline    # no API calls: dataset and grounding checks
uv run pytest evals/tests -q                 # offline unit tests

cd frontend && npm run lint && npm test      # frontend checks
```

## Project Structure

```
AuditTrail-AI/
├── backend/
│   ├── api/            main.py (FastAPI app, serves frontend/dist), endpoints.py, schemas.py
│   ├── agent/          agents.py (ProcurementSupervisor), tools.py, prompts.py, middleware.py
│   ├── rag/            data_ingestion, document_store, embeddings, llm, retrieval, vector_store
│   ├── config/         settings.py (env-driven, APP_MODE switch)
│   ├── logger/         custom_logger.py (structlog, GCS flush in cloud mode)
│   ├── exceptions/     ConfigurationError, IngestionError
│   └── try_*.py        scratch scripts for exercising individual components
├── frontend/           React + Vite + TypeScript + Tailwind + shadcn/ui
│   └── src/            pages, components (Audit, RagQA, DocumentUpload, SystemStatus), lib/api.ts
├── evals/
│   ├── golden_dataset.jsonl   46 Q&A items with evidence
│   ├── run_eval.py            entry point
│   ├── metrics.py, judge.py, grounding.py, dataset.py, report.py
│   ├── thresholds.json        CI quality gate
│   ├── results/               timestamped JSON and Markdown reports
│   └── tests/                 offline pytest suite
├── sample_docs/        9 fictional PDFs (contracts, policies, audit report, invoice register)
├── scripts/            generate_sample_docs.py (deterministic, reportlab)
├── docs/images/        architecture diagram and UI screenshots
├── .github/workflows/  deploy.yml (GCP Cloud Run), evals.yml (offline checks + gated eval)
├── Dockerfile          multi-stage: frontend build, then FastAPI on :8080
├── pyproject.toml, uv.lock, requirements*.txt
└── .env.example
```

## App Demo

Screenshots were captured from the Docker image built locally and run as a container (`APP_MODE=local`, 9 sample PDFs indexed through the UI).

### Architecture

![Architecture](docs/images/architecture.png)

### Running application

**Document ingestion:** nine PDFs indexed into Chroma from the browser.

![Index Documents](docs/images/ui-index-documents.png)

**Grounded Q&A:** a cited fact is returned from the tariff schedule, and an out-of-scope question is refused instead of answered.

![RAG Q&A](docs/images/ui-rag-qa.png)

**Procurement audit:** three specialist agents run in sequence, then the CFO memo is generated.

![Procurement Audit](docs/images/ui-procurement-audit.png)

**System status:** mode, models, storage and vector store of the running container.

![System Status](docs/images/ui-system-status.png)

## Evaluation Results

Run on 2026-12-03 over the 9 sample PDFs: **46 questions** (43 answerable, 3 unanswerable), `similarity` retriever, `gemini-3.8-flash` as both generator and judge, **0 errors, gate PASSED**. The full report is in [`evals/results/eval_20261203_111352_similarity.md`](evals/results/eval_20261203_111352_similarity.md).

| Metric | Score | Gate threshold | Status |
|---|---|---|---|
| hit_rate@5 | 0.977 | 0.850 | PASS |
| recall@5 | 0.977 | 0.800 | PASS |
| evidence_recall@5 | 0.907 | 0.600 | PASS |
| MRR | 0.977 | 0.600 | PASS |
| keyword_recall | 0.849 | 0.600 | PASS |
| faithfulness | 0.993 | 0.850 | PASS |
| answer_relevance | 0.929 | 0.750 | PASS |
| correctness | 0.875 | 0.700 | PASS |
| refusal_accuracy | 1.000 | 0.660 | PASS |
| false_refusal_rate | 0.116 | n/a | informational |

Retrieval at k=1 / 3 / 5: hit rate 0.977 / 0.977 / 0.977; evidence recall 0.558 / 0.849 / 0.907.

| Question category | Count | Correctness |
|---|---|---|
| factual | 16 | 0.812 |
| numeric | 24 | 0.885 |
| multi_hop | 3 | 1.000 |
| unanswerable | 3 | 1.000 |

**Method.** Each golden item carries a reference answer, expected keywords and evidence text that is verified against the PDFs. Retrieval is scored with hit rate, recall, evidence recall and MRR; answers are scored by keyword recall and an LLM judge (faithfulness, relevance, correctness); refusal accuracy checks that unanswerable questions are declined. CI runs the offline checks on every change and the full gated run when the `GOOGLE_API_KEY` secret is available.

**Known weaknesses.** The five lowest-scoring answers (q006, q011, q018, q026, q003) are retrieval misses on exact identifiers or table rows, such as an AP document number, a SKU and an Incoterm in a long contract. The system refused instead of guessing, which is why faithfulness stays at 0.993 while the false-refusal rate is 0.116. Next steps: hybrid retrieval (BM25 plus vectors), a reranker, and table-aware chunking.

## Contributing

Contributions and suggestions are welcome.

1. Fork the repository and create a branch (`feature/short-description`).
2. Keep changes focused and the code readable; update this README when behaviour changes.
3. Before opening a pull request, run `uv run pytest evals/tests -q`, `uv run python evals/run_eval.py --offline`, and `npm run lint && npm test` in `frontend/`. If you regenerate the sample PDFs, the offline checks must still pass.
4. Never commit secrets (`.env`, service-account keys).
5. Open a pull request describing what changed and why; include eval results if retrieval or prompts changed.

## License

Released under the [MIT License](LICENSE).
