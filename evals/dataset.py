"""Golden dataset: load and validate the hand-written Q&A pairs in golden_dataset.jsonl.

One line = one test case:

    {"id": "q001",
     "question": "...",
     "reference_answer": "...",                 # what a good answer says
     "expected_sources": ["file.pdf", ...],      # documents that hold the answer ([] = not answerable)
     "evidence": ["verbatim passage", ...],      # text copied from those PDFs
     "must_include": ["Net-45", ...],            # key facts a correct answer must mention
     "category": "factual|numeric|multi_hop|unanswerable",
     "difficulty": "easy|medium|hard"}

Pydantic validates every line, so a typo in the dataset fails fast with the line number.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, model_validator

EVALS_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = EVALS_DIR / "golden_dataset.jsonl"


class GoldenExample(BaseModel):
    id: str
    question: str = Field(min_length=5)
    reference_answer: str = Field(min_length=1)
    expected_sources: list[str] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)
    must_include: list[str] = Field(default_factory=list)
    category: Literal["factual", "numeric", "multi_hop", "unanswerable"]
    difficulty: Literal["easy", "medium", "hard"] = "medium"

    @property
    def answerable(self) -> bool:
        return self.category != "unanswerable"

    @model_validator(mode="after")
    def _consistent(self) -> "GoldenExample":
        if self.answerable and not (self.expected_sources and self.evidence):
            raise ValueError(f"{self.id}: answerable questions need expected_sources and evidence")
        if not self.answerable and self.expected_sources:
            raise ValueError(f"{self.id}: unanswerable questions must have no expected_sources")
        return self


def load_dataset(path: str | Path = DEFAULT_DATASET) -> list[GoldenExample]:
    """Read the JSONL file and return validated examples. Raises ValueError on the first bad line."""
    examples: list[GoldenExample] = []
    with open(path, encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                examples.append(GoldenExample.model_validate(json.loads(line)))
            except (json.JSONDecodeError, ValidationError) as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc

    ids = [e.id for e in examples]
    duplicates = {i for i in ids if ids.count(i) > 1}
    if duplicates:
        raise ValueError(f"Duplicate ids in dataset: {sorted(duplicates)}")
    return examples
