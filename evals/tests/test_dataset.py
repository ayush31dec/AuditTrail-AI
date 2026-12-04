"""The golden dataset must be valid and grounded in sample_docs/ (no API key needed)."""
from evals.dataset import load_dataset
from evals.grounding import check_grounding


def test_dataset_is_valid_and_sized():
    examples = load_dataset()
    assert 30 <= len(examples) <= 50
    assert {e.category for e in examples} >= {"factual", "numeric", "multi_hop", "unanswerable"}


def test_every_evidence_passage_is_in_its_source_pdf():
    assert check_grounding(load_dataset()) == []
