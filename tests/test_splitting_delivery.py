"""Synthetic checks of the splitting delivery estimands and missingness treatment."""

import itertools
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "extensions"))

import deferred_correctness
import splitting_delivery
import splitting_delivery_verify as check


def row(item, rep, before, after, changed, paper="P1"):
    return {
        "item_id": item,
        "representation": rep,
        "paper_id": paper,
        "baseline_status": before,
        "intervention_status": after,
        "context_changed": str(changed),
        "change_type": ("new_fragment_included" if changed else "unchanged"),
        "index_failure_case": "",
    }


def within(rows):
    data = [
        (
            r["paper_id"],
            [splitting_delivery.label(r, "baseline"), splitting_delivery.label(r, "intervention")],
        )
        for r in rows
    ]
    return splitting_delivery.estimate(data, [-1, 1])


def test_unresolved_on_an_identical_context_is_one_unknown():
    e = within([row("q", "JATS", "unresolved", "unresolved", False)])
    assert (e["bound_low"], e["bound_high"]) == (0, 0)
    assert (e["unconstrained_bound_low"], e["unconstrained_bound_high"]) == (-1, 1)
    assert e["complete"] == 0 and e["estimate"] is None and e["ci_low"] is None


def test_unresolved_on_a_changed_context_is_two_unknowns():
    e = within([row("q", "JATS", "unresolved", "unresolved", True)])
    assert (e["bound_low"], e["bound_high"]) == (-1, 1)


def test_publication_without_complete_observations_leaves_the_estimate_but_not_the_bounds():
    rows = [
        row("a", "JATS", "not_delivered", "delivered", True, "P1"),
        row("b", "JATS", "delivered", "delivered", True, "P2"),
        row("c", "JATS", "delivered", "unresolved", True, "P3"),
    ]
    e = within(rows)
    assert (e["planned"], e["complete"], e["planned_publications"], e["publications"]) == (
        3,
        2,
        3,
        2,
    )
    assert e["estimate"] == 0.5 and e["publication_weighted"] == 0.5
    assert e["bound_low"] == 0 and e["bound_high"] == pytest.approx(1 / 3)
    assert e["ci_low"] is not None


def test_four_cell_change_uses_one_population_and_shared_unknowns():
    rows = [
        row("a", "JATS", "not_delivered", "delivered", True),
        row("a", "PDF_DOCLING", "delivered", "delivered", True),
        row("b", "JATS", "unresolved", "unresolved", False),
        row("b", "PDF_DOCLING", "delivered", "not_delivered", True),
        row("c", "JATS", "delivered", "delivered", True),
        row("c", "PDF_DOCLING", "unresolved", "delivered", True),
    ]
    value = splitting_delivery.core(rows)["contrast"]
    assert value["baseline_own_pairs"]["complete"] == 1
    assert value["intervention_own_pairs"]["complete"] == 2
    assert (
        value["baseline_four_cell_set"]["complete"]
        == value["intervention_four_cell_set"]["complete"]
        == 1
    )
    change = value["change_four_cell"]
    assert change["complete"] == 1 and change["estimate"] == 1
    # b: the JATS unknown cancels, leaving +1; c: the PDF baseline unknown ranges over 0..1
    assert change["bound_low"] == pytest.approx((1 + 1 - 1) / 3)
    assert change["bound_high"] == pytest.approx((1 + 1 + 0) / 3)


def test_linear_bounds_equal_exhaustive_enumeration():
    rng = random.Random(1)
    for _ in range(300):
        values = [rng.choice([0, 1, "x", "y"]) for _ in range(4)]
        coefficients = [-1, 1, 1, -1]
        names = sorted({v for v in values if isinstance(v, str)})
        every = [
            sum(c * dict(zip(names, bits)).get(v, v) for c, v in zip(coefficients, values))
            for bits in itertools.product((0, 1), repeat=len(names))
        ]
        assert splitting_delivery.extremes(values, coefficients) == (min(every), max(every))


def test_verifier_bootstrap_matches_the_frozen_one():
    clusters = {f"P{i}": [random.Random(i).choice([0, 1]) for _ in range(i + 1)] for i in range(6)}
    for weighting in ("item", "publication"):
        assert check.interval(clusters, weighting) == pytest.approx(
            deferred_correctness.boot(clusters, weighting)
        )
    assert check.interval({"P1": [1]}, "item") == (None, None)


def test_transitions():
    assert splitting_delivery.transition("not_delivered", "delivered") == "recovered"
    assert splitting_delivery.transition("delivered", "not_delivered") == "new_failure"
    assert splitting_delivery.transition("delivered", "unresolved") == "unresolved_transition"
