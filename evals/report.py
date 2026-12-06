"""Turn per-question results into a summary, compare it with thresholds and save the reports.

Each run writes two files to evals/results/ with the same timestamp:
    eval_<YYYYmmdd_HHMMSS>_<retriever>.json   everything: config, summary, every question's details
    eval_<YYYYmmdd_HHMMSS>_<retriever>.md     a readable summary table (good for PRs and LinkedIn posts)
"""
from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from evals.metrics import mean

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def summarise(rows: list[dict], k_values: list[int]) -> dict:
    """Average the per-question metrics. Retrieval metrics only use answerable questions."""
    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]

    retrieval = {}
    for k in k_values:
        retrieval[f"hit_rate@{k}"] = mean([r["retrieval"][f"hit@{k}"] for r in answerable])
        retrieval[f"recall@{k}"] = mean([r["retrieval"][f"recall@{k}"] for r in answerable])
        retrieval[f"evidence_recall@{k}"] = mean([r["retrieval"][f"evidence@{k}"] for r in answerable])
    retrieval["mrr"] = mean([r["retrieval"]["reciprocal_rank"] for r in answerable])

    answer = {"keyword_recall": mean([r.get("keyword_recall") for r in answerable])}
    judged = [r for r in rows if r.get("judge")]
    for name in ("faithfulness", "answer_relevance", "correctness"):
        answer[name] = mean([r["judge"][name] for r in judged])
    answer["refusal_accuracy"] = mean([1.0 if r.get("refused") else 0.0 for r in unanswerable])
    answer["false_refusal_rate"] = mean([1.0 if r.get("refused") else 0.0 for r in answerable])

    by_category: dict[str, dict] = defaultdict(lambda: {"count": 0})
    for r in rows:
        by_category[r["category"]]["count"] += 1
    for category in by_category:
        subset = [r for r in judged if r["category"] == category]
        by_category[category]["correctness"] = mean([r["judge"]["correctness"] for r in subset])

    return {
        "questions": len(rows),
        "answerable": len(answerable),
        "errors": sum(1 for r in rows if r.get("error")),
        "retrieval": retrieval,
        "answer": answer,
        "by_category": dict(by_category),
        "latency_seconds_avg": mean([r.get("latency_seconds") for r in rows]),
    }


def check_thresholds(summary: dict, thresholds: dict) -> tuple[list[str], list[str]]:
    """Return (failures, skipped). A metric that was not measured (e.g. --skip-judge) is skipped, not failed."""
    failures, skipped = [], []
    for group in ("retrieval", "answer"):
        for name, minimum in thresholds.get(group, {}).items():
            value = summary.get(group, {}).get(name)
            if value is None:
                skipped.append(name)
            elif value < minimum:
                failures.append(f"{name} = {value:.3f} is below the threshold {minimum:.2f}")
    return failures, skipped


def _fmt(value) -> str:
    return "-" if value is None else f"{value:.3f}"


def to_markdown(report: dict) -> str:
    s, cfg = report["summary"], report["config"]
    lines = [
        f"# AuditTrail-AI evaluation - {report['timestamp']}",
        "",
        f"Retriever: `{cfg['retriever']}` | LLM: `{cfg['llm_model']}` | Judge: `{cfg['judge_model']}` | "
        f"Questions: {s['questions']} ({s['answerable']} answerable) | Errors: {s['errors']}",
        "",
        "| Metric | Score | Threshold | Status |",
        "|---|---|---|---|",
    ]
    for group in ("retrieval", "answer"):
        for name, value in s[group].items():
            minimum = report["thresholds"].get(group, {}).get(name)
            status = "" if minimum is None or value is None else ("PASS" if value >= minimum else "FAIL")
            lines.append(f"| {name} | {_fmt(value)} | {_fmt(minimum)} | {status} |")
    lines += ["", "## Correctness by category", "", "| Category | Questions | Correctness |", "|---|---|---|"]
    for category, values in sorted(s["by_category"].items()):
        lines.append(f"| {category} | {values['count']} | {_fmt(values.get('correctness'))} |")

    weakest = sorted((r for r in report["results"] if r.get("judge")), key=lambda r: r["judge"]["correctness"])[:5]
    if weakest:
        lines += ["", "## Weakest answers", ""]
        for r in weakest:
            lines.append(f"- **{r['id']}** ({_fmt(r['judge']['correctness'])}) {r['question']}  ")
            lines.append(f"  Judge: {r['judge']['reasoning']}")
    lines += ["", f"Gate: **{'PASSED' if report['gate']['passed'] else 'FAILED'}**"]
    lines += [f"- {f}" for f in report["gate"]["failures"]]
    return "\n".join(lines) + "\n"


def save_report(report: dict, results_dir: Path = RESULTS_DIR) -> tuple[Path, Path]:
    results_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    base = results_dir / f"eval_{stamp}_{report['config']['retriever']}"
    json_path, md_path = base.with_suffix(".json"), base.with_suffix(".md")
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(to_markdown(report), encoding="utf-8")
    return json_path, md_path
