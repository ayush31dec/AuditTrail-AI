"""Run the Meridian-AI RAG evaluation on the golden dataset.

    golden_dataset.jsonl -> index sample_docs/ -> for each question:
        1. retrieval  : vector search top-k            -> hit@k, recall@k, evidence@k, MRR
        2. generation : the app's own retriever + prompt + Gemini -> answer
        3. grading    : keyword recall + LLM judge (faithfulness, relevance, correctness)
    -> summary -> evals/results/eval_<timestamp>_<retriever>.json/.md -> quality gate (exit code 1 on failure)

Run from the repo root:

    uv run python evals/run_eval.py                       # full run (needs GOOGLE_API_KEY in .env)
    uv run python evals/run_eval.py --limit 5             # quick smoke run on 5 questions
    uv run python evals/run_eval.py --retriever multiquery
    uv run python evals/run_eval.py --offline             # no API calls: validate + grounding check only

The evaluation uses its OWN Chroma index in .meridian/eval/ (APP_MODE is forced to local),
so it never touches the documents you uploaded through the app.
Without GOOGLE_API_KEY the script falls back to --offline and exits 0, which keeps CI green on forks.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
EVAL_DATA_DIR = REPO_ROOT / ".meridian" / "eval"  # .meridian/ is already git-ignored

# These must be set BEFORE the backend's settings module is imported.
os.environ["APP_MODE"] = "local"
os.environ["LOCAL_DATA_DIR"] = str(EVAL_DATA_DIR)
os.environ["CHROMA_COLLECTION"] = "meridian_eval"
for path in (REPO_ROOT, BACKEND_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from evals.dataset import DEFAULT_DATASET, GoldenExample, load_dataset  # noqa: E402
from evals.grounding import SAMPLE_DOCS, check_grounding  # noqa: E402
from evals.metrics import (  # noqa: E402
    evidence_at_k,
    hit_at_k,
    is_refusal,
    keyword_recall,
    recall_at_k,
    reciprocal_rank,
)
from evals.report import check_thresholds, save_report, summarise  # noqa: E402

THRESHOLDS_FILE = REPO_ROOT / "evals" / "thresholds.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Meridian-AI retrieval and answers on the golden dataset.")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET), help="Path to the golden JSONL file")
    parser.add_argument("--retriever", default="similarity", choices=["similarity", "multiquery", "contextual"],
                        help="Retrieval strategy used to generate answers (same as the app's options)")
    parser.add_argument("--k", type=int, default=5, help="Top-k chunks used for the retrieval metrics")
    parser.add_argument("--limit", type=int, default=0, help="Only evaluate the first N questions (0 = all)")
    parser.add_argument("--skip-judge", action="store_true", help="Skip the LLM judge (cheaper; fewer metrics)")
    parser.add_argument("--offline", action="store_true", help="No API calls: dataset validation and grounding only")
    parser.add_argument("--rebuild-index", action="store_true", help="Re-embed sample_docs/ even if unchanged")
    parser.add_argument("--sleep", type=float, default=0.0, help="Seconds to wait between questions (rate limits)")
    parser.add_argument("--no-gate", action="store_true", help="Always exit 0, even if scores are below thresholds")
    parser.add_argument("--verbose", action="store_true", help="Show the app's JSON logs")
    return parser.parse_args()


def with_retry(fn, *args, attempts: int = 4, **kwargs):
    """Call fn, retrying with backoff (2s, 4s, 8s). Gemini's free tier returns 429 errors under load."""
    for attempt in range(1, attempts + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - the SDKs raise many different error types
            if attempt == attempts:
                raise
            wait = 2 ** attempt
            print(f"    retry {attempt}/{attempts - 1} in {wait}s: {type(exc).__name__}: {str(exc)[:120]}")
            time.sleep(wait)


# ---------------------------------------------------------------------------
# Index: embed sample_docs/ into the evaluation Chroma collection
# ---------------------------------------------------------------------------

def _index_fingerprint() -> dict:
    from config.settings import settings
    from rag.data_ingestion import CHUNK_OVERLAP, CHUNK_SIZE

    return {
        "files": {p.name: p.stat().st_size for p in sorted(SAMPLE_DOCS.glob("*.pdf"))},
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "embedding_model": settings.local_embedding_model_name,
    }


def ensure_index(rebuild: bool) -> None:
    """Embed sample_docs/ once; re-embed only when the PDFs, chunking or embedding model change."""
    from rag.data_ingestion import ingest_pdf

    manifest = EVAL_DATA_DIR / "index_manifest.json"
    fingerprint = _index_fingerprint()
    if not rebuild and manifest.exists() and json.loads(manifest.read_text()) == fingerprint:
        print("Index is up to date (.meridian/eval).")
        return

    print("Building evaluation index from sample_docs/ ...")
    shutil.rmtree(EVAL_DATA_DIR / "chroma", ignore_errors=True)
    for pdf in sorted(SAMPLE_DOCS.glob("*.pdf")):
        result = with_retry(ingest_pdf, str(pdf), source=pdf.name)
        print(f"  {pdf.name}: {result['pages']} pages, {result['chunks']} chunks")
    EVAL_DATA_DIR.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(fingerprint, indent=2))


# ---------------------------------------------------------------------------
# One question
# ---------------------------------------------------------------------------

def evaluate_one(example: GoldenExample, retriever: str, k: int, use_judge: bool) -> dict:
    from langchain_core.output_parsers import StrOutputParser

    from rag.llm import get_llm
    from rag.retrieval import ANSWER_PROMPT, build_retriever, format_docs
    from rag.vector_store import get_vector_store

    row: dict = {
        "id": example.id, "question": example.question, "category": example.category,
        "difficulty": example.difficulty, "answerable": example.answerable,
        "expected_sources": example.expected_sources, "reference_answer": example.reference_answer,
    }
    started = time.perf_counter()

    # 1. Retrieval quality: rank the top-k chunks for the question
    ranked = with_retry(get_vector_store().similarity_search, example.question, k=k)
    sources = [d.metadata.get("source", "") for d in ranked]
    texts = [d.page_content for d in ranked]
    row["retrieved_sources"] = sources
    k_values = sorted({1, 3, k})
    if example.answerable:
        row["retrieval"] = {"reciprocal_rank": reciprocal_rank(sources, example.expected_sources)}
        for kk in k_values:
            row["retrieval"][f"hit@{kk}"] = hit_at_k(sources, example.expected_sources, kk)
            row["retrieval"][f"recall@{kk}"] = recall_at_k(sources, example.expected_sources, kk)
            row["retrieval"][f"evidence@{kk}"] = evidence_at_k(texts, example.evidence, kk)

    # 2. Answer exactly as the app does: the chosen retriever -> ANSWER_PROMPT -> Gemini
    docs = with_retry(build_retriever(retriever).invoke, example.question)
    context = format_docs(docs)
    answer_chain = ANSWER_PROMPT | get_llm() | StrOutputParser()
    answer = with_retry(answer_chain.invoke, {"context": context, "input": example.question})
    row["latency_seconds"] = round(time.perf_counter() - started, 2)
    row["answer"] = answer
    row["answer_sources"] = sorted({d.metadata.get("source", "") for d in docs})
    row["refused"] = is_refusal(answer)
    row["keyword_recall"] = keyword_recall(answer, example.must_include)

    # 3. LLM judge
    if use_judge:
        from evals.judge import judge_answer

        row["judge"] = with_retry(judge_answer, example.question, context, answer, example.reference_answer)
    return row


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    args = parse_args()
    thresholds = json.loads(THRESHOLDS_FILE.read_text())

    examples = load_dataset(args.dataset)
    print(f"Loaded {len(examples)} golden examples from {Path(args.dataset).name}")

    problems = check_grounding(examples)
    if problems:
        print("Grounding check FAILED - the dataset does not match sample_docs/:")
        print("\n".join(f"  - {p}" for p in problems))
        return 1
    print("Grounding check passed: every evidence passage was found in its source PDF.")

    from config.settings import settings  # safe now: env vars above are already set

    if not args.verbose:
        logging.getLogger().setLevel(logging.WARNING)

    if args.offline or not settings.GOOGLE_API_KEY:
        if not args.offline:
            print("GOOGLE_API_KEY is not set: skipping retrieval and answer metrics (offline mode).")
        print("Offline checks passed.")
        return 0

    ensure_index(args.rebuild_index)

    if args.limit:
        examples = examples[: args.limit]
    rows = []
    for number, example in enumerate(examples, 1):
        print(f"[{number}/{len(examples)}] {example.id} {example.question[:70]}")
        try:
            rows.append(evaluate_one(example, args.retriever, args.k, use_judge=not args.skip_judge))
        except Exception as exc:  # noqa: BLE001 - one failing question must not stop the run
            print(f"    ERROR: {type(exc).__name__}: {exc}")
            rows.append({"id": example.id, "question": example.question, "category": example.category,
                         "answerable": example.answerable, "error": f"{type(exc).__name__}: {exc}"})
        if args.sleep:
            time.sleep(args.sleep)

    scored = [r for r in rows if not r.get("error")]
    summary = summarise(scored, sorted({1, 3, args.k}))
    summary["errors"] = len(rows) - len(scored)
    failures, skipped = check_thresholds(summary, thresholds)
    if summary["errors"]:
        failures.append(f"{summary['errors']} question(s) failed with an error")

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": {
            "dataset": Path(args.dataset).name, "retriever": args.retriever, "k": args.k,
            "limit": args.limit, "llm_model": settings.llm_model_name,
            "judge_model": None if args.skip_judge else (os.getenv("EVAL_JUDGE_MODEL") or settings.llm_model_name),
            "embedding_model": settings.local_embedding_model_name,
        },
        "thresholds": {k: v for k, v in thresholds.items() if not k.startswith("_")},
        "summary": summary,
        "gate": {"passed": not failures, "failures": failures, "skipped": skipped},
        "results": rows,
    }
    json_path, md_path = save_report(report)

    print("\nRetrieval:", json.dumps(summary["retrieval"]))
    print("Answer:   ", json.dumps(summary["answer"]))
    print(f"Reports:   {json_path.relative_to(REPO_ROOT)}  |  {md_path.relative_to(REPO_ROOT)}")
    if failures:
        print("\nQuality gate FAILED:\n" + "\n".join(f"  - {f}" for f in failures))
        return 0 if args.no_gate else 1
    print("\nQuality gate passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
