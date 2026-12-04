"""Offline check that the golden dataset is really grounded in sample_docs/.

For every answerable question, each evidence passage must be found in one of its
expected_sources PDFs. This catches a dataset that drifted from the documents (for
example after regenerating the PDFs) without any API key, so CI can always run it.
"""
from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

from pypdf import PdfReader

from evals.dataset import GoldenExample
from evals.metrics import passage_found

SAMPLE_DOCS = Path(__file__).resolve().parents[1] / "sample_docs"
logging.getLogger("pypdf").setLevel(logging.ERROR)  # hide harmless "incorrect startxref" warnings


@lru_cache(maxsize=None)
def pdf_text(path: Path) -> str:
    return "\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)


def check_grounding(examples: list[GoldenExample], docs_dir: Path = SAMPLE_DOCS) -> list[str]:
    """Return a list of problems; an empty list means every evidence passage was found."""
    problems: list[str] = []
    for example in examples:
        for source in example.expected_sources:
            if not (docs_dir / source).exists():
                problems.append(f"{example.id}: source file not found: {source}")
        texts = [pdf_text(docs_dir / s) for s in example.expected_sources if (docs_dir / s).exists()]
        for passage in example.evidence:
            if not any(passage_found(passage, text, min_coverage=1.0) for text in texts):
                problems.append(f"{example.id}: evidence not found in {example.expected_sources}: {passage[:70]!r}")
    return problems
