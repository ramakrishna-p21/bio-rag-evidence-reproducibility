"""mechanism analysis: synthetic tests of the decision-validation and aggregation helpers."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "extensions"))
evidence_loss_analysis = pytest.importorskip("evidence_loss_analysis")


def row(**over):
    r = {f: "no" for f in evidence_loss_analysis.FLAGS} | {
        "set_route_summary": "S1 component_in_excluded_unit: u0000001; partial_indexed: k0000001",
        "notes": "",
        "F1_canonical_not_indexed": "yes",
        "F2_oversized_exclusion_affects_required_evidence": "yes",
        "F2_scope": "all_routes_lost",
        "earliest_verified_failure_stage": "index",
        "sufficient_indexed_evidence_ruled_out": "yes",
        "confidence": "high",
    }
    return r | over


CASE = {
    "document": "D-000001",
    "top": {"k0000001": (3, "included"), "k0000002": (12, "not_processed")},
}
DOC = {
    "units": {"u0000001": ("paragraph", 395, "x")},
    "chunks": {"k0000001": 10, "k0000002": 20},
    "sources": set(),
}


def test_consistent_row_has_no_errors():
    assert evidence_loss_analysis.consistency_errors(row()) == []


@pytest.mark.parametrize(
    "change",
    [
        {
            "sufficient_indexed_evidence_ruled_out": "cannot_rule_out"
        },  # index diagnosis without ruling out
        {"F2_scope": "uncertain"},
        {"earliest_verified_failure_stage": "assembly"},  # needs F4=yes and a surviving route
        {"F2_oversized_exclusion_affects_required_evidence": "no"},
        {"confidence": "certain"},
        {"F3_indexed_not_retrieved": ""},
    ],
)
def test_inconsistent_rows_are_reported_not_repaired(change):
    r = row(**change)
    before = dict(r)
    assert evidence_loss_analysis.consistency_errors(r)
    assert r == before


def test_cited_units_come_from_route_summary_only_in_order():
    r = row(set_route_summary="u0000002 and u0000001, again u0000002", notes="also u0000003")
    assert evidence_loss_analysis.cited_units(r) == ["u0000002", "u0000001"]


def test_claims_that_agree_pass():
    r = row(notes="u0000001 (395 tokens); k0000002 rank 12 not_processed; included k0000001")
    errors, n = evidence_loss_analysis.claim_checks(r, CASE, DOC)
    assert errors == [] and n["token_claims"] == 1 and n["rank_claims"] == 1


@pytest.mark.parametrize(
    "note",
    [
        "u0000001 (400 tokens)",
        "k0000002 rank 11",
        "k0000001 (rank 3, nonfitting)",
        "included k0000002",
        "see kfffffff",
        "u0000009",
    ],
)
def test_wrong_claims_and_unresolved_handles_are_reported(note):
    errors, _ = evidence_loss_analysis.claim_checks(row(notes=note), CASE, DOC)
    assert errors


def test_write_once(tmp_path):
    p = tmp_path / "a.csv"
    evidence_loss_analysis.write(p, "a\r\n")
    evidence_loss_analysis.write(p, "a\r\n")
    assert p.read_bytes() == b"a\r\n"  # line endings preserved byte for byte
    with pytest.raises(SystemExit):
        evidence_loss_analysis.write(p, "b\n")


def test_eligible_and_failure_denominators_are_distinct():
    rows = [
        {"representation": "JATS", "s": "index"},
        {"representation": "PDF_DOCLING", "s": "assembly"},
    ]
    out = evidence_loss_analysis.table_rows(
        rows, ("index",), "s", {"JATS": 305, "PDF_DOCLING": 305, "ALL": 610}
    )
    j = next(r for r in out if r["representation"] == "JATS")
    assert (j["proportion_of_confirmed_failures"], j["proportion_of_eligible_observations"]) == (
        1.0,
        round(1 / 305, 4),
    )
