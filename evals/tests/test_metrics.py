"""Unit tests for the deterministic metrics (no API key needed)."""
from evals.metrics import (
    evidence_at_k,
    hit_at_k,
    is_refusal,
    keyword_recall,
    passage_found,
    recall_at_k,
    reciprocal_rank,
    source_name,
)

EXPECTED = ["policy.pdf", "contract.pdf"]
RETRIEVED = ["local://report.pdf", "gs://bucket/uploads/contract.pdf", "policy.pdf"]


def test_source_name_strips_prefixes():
    assert source_name("local://a.pdf") == "a.pdf"
    assert source_name("gs://bucket/uploads/a.pdf") == "a.pdf"
    assert source_name("C:\\docs\\a.pdf") == "a.pdf"


def test_hit_and_recall_at_k():
    assert hit_at_k(RETRIEVED, EXPECTED, 1) == 0.0
    assert hit_at_k(RETRIEVED, EXPECTED, 2) == 1.0
    assert recall_at_k(RETRIEVED, EXPECTED, 2) == 0.5
    assert recall_at_k(RETRIEVED, EXPECTED, 3) == 1.0


def test_reciprocal_rank():
    assert reciprocal_rank(RETRIEVED, EXPECTED) == 0.5
    assert reciprocal_rank(["x.pdf"], EXPECTED) == 0.0


def test_passage_found_ignores_line_breaks_and_partial_cuts():
    chunk = "Payment terms are Net-45 days\nfrom receipt of a correct invoice. The Buyer may"
    assert passage_found("Payment terms are Net-45 days from receipt of a correct invoice.", chunk)
    assert not passage_found("Liquidated damages are capped at 10 percent.", chunk)


def test_evidence_at_k():
    chunks = ["alpha beta gamma", "the cap is 10 percent of the order"]
    assert evidence_at_k(chunks, ["the cap is 10 percent"], 1) == 0.0
    assert evidence_at_k(chunks, ["the cap is 10 percent"], 2) == 1.0


def test_keyword_recall():
    assert keyword_recall("Terms are Net-45 with a 1.5% discount", ["Net-45", "1.5"]) == 1.0
    assert keyword_recall("Terms are Net-30", ["Net-45", "Net-30"]) == 0.5
    assert keyword_recall("anything", []) is None


def test_is_refusal():
    assert is_refusal("I don't know based on the provided context.")
    assert is_refusal("The documents do not contain this information.")
    assert not is_refusal("Revenue was EUR 2.84 billion.")
