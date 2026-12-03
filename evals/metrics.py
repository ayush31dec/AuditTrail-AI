"""Deterministic metrics: pure functions, no LLM calls, so they are cheap and unit-tested.

Retrieval metrics (did the search bring back the right material?)
    hit@k            1 if ANY of the top-k chunks comes from an expected document, else 0
    recall@k         share of the expected documents that appear in the top-k chunks
                     (matters for multi-hop questions that need two documents)
    evidence@k       share of the evidence passages that are found inside one of the top-k chunks
                     (stricter than hit@k: right document AND right passage)
    reciprocal rank  1 / position of the first chunk from an expected document (averaged = MRR)

Answer metric
    keyword_recall   share of the must_include facts (numbers, names) that appear in the answer
"""
from __future__ import annotations

import os
import re

_TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")


def normalise(text: str) -> str:
    """Lower-case and collapse whitespace, so PDF line breaks do not matter."""
    return " ".join(text.lower().split())


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(normalise(text))


def source_name(source: str | None) -> str:
    """'local://file.pdf', 'gs://bucket/uploads/file.pdf' and 'file.pdf' all become 'file.pdf'."""
    return os.path.basename((source or "").replace("\\", "/"))


def hit_at_k(retrieved_sources: list[str], expected: list[str], k: int) -> float:
    top = {source_name(s) for s in retrieved_sources[:k]}
    return 1.0 if top & set(expected) else 0.0


def recall_at_k(retrieved_sources: list[str], expected: list[str], k: int) -> float:
    if not expected:
        return 0.0
    top = {source_name(s) for s in retrieved_sources[:k]}
    return len(top & set(expected)) / len(set(expected))


def reciprocal_rank(retrieved_sources: list[str], expected: list[str]) -> float:
    for rank, source in enumerate(retrieved_sources, 1):
        if source_name(source) in expected:
            return 1.0 / rank
    return 0.0


def passage_found(evidence: str, chunk: str, min_coverage: float = 0.8) -> bool:
    """True if the evidence text is inside the chunk.

    Exact match after normalising first; otherwise at least `min_coverage` of the evidence
    tokens must appear in the chunk (handles a passage cut by the 1000-character chunk boundary).
    """
    if normalise(evidence) in normalise(chunk):
        return True
    wanted = tokens(evidence)
    if not wanted:
        return False
    present = set(tokens(chunk))
    return sum(t in present for t in wanted) / len(wanted) >= min_coverage


def evidence_at_k(retrieved_texts: list[str], evidence: list[str], k: int) -> float:
    if not evidence:
        return 0.0
    top = retrieved_texts[:k]
    found = sum(any(passage_found(e, chunk) for chunk in top) for e in evidence)
    return found / len(evidence)


def keyword_recall(answer: str, must_include: list[str]) -> float | None:
    """Share of key facts present in the answer. None when the question lists no key facts."""
    if not must_include:
        return None
    text = normalise(answer)
    return sum(normalise(word) in text for word in must_include) / len(must_include)


_REFUSAL = re.compile(
    r"(don't know|do not know|not (?:contain|mention|include|provide|available)|no information|"
    r"cannot (?:find|answer|determine)|can't (?:find|answer|determine)|unable to (?:find|answer|determine)|"
    r"not (?:in|found in) the (?:context|documents?))",
    re.IGNORECASE,
)


def is_refusal(answer: str) -> bool:
    """Heuristic: did the model say it does not know? Used for the unanswerable questions."""
    return bool(_REFUSAL.search(answer.replace("’", "'")))


def mean(values: list[float | None]) -> float | None:
    real = [v for v in values if v is not None]
    return round(sum(real) / len(real), 4) if real else None
