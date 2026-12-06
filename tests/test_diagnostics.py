"""diagnostics: targeted tests for pure logic (bounds enumeration, minimum flips, unrelated-change check, text matching)."""

import importlib.util
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "extensions"))
sys.path.insert(0, str(ROOT / "src"))


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "extensions" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


audit = load("scorer_audit_sensitivity")
orig = load("original_campaign_diagnostics")
mech = load("evidence_loss_trace")
index = load("oversized_unit_census")


def row(item, ext, cond, status, variant="rewrite", basis="deterministic"):
    return {
        "item_id": item,
        "paper_id": "P" + item,
        "answer_class": "categorical_conclusion",
        "ext_id": ext,
        "condition": cond,
        "variant": variant,
        "stage_b_status": "delivered",
        "stage_c_status": status,
        "stage_c_basis": basis,
        "stage_c_reason": "answer_shape_mismatch",
    }


def integ(ext, cond, cls, item="a"):
    return {
        "ext_id": ext,
        "condition": cond,
        "audit_classification": cls,
        "item_id": item,
        "paper_id": "P" + item,
        "variant": "rewrite",
        "answer_class": "x",
        "frozen_reason": "answer_shape_mismatch",
        "audit_set": "incorrect",
    }


def toy():
    rows, ig = [], []
    for e in ("e1", "e2"):
        rows += [row("a", e, "JATS", "incorrect"), row("a", e, "PDF_DOCLING", "correct")]
    ig = [
        integ("e1", "JATS", "format_or_scorer_limitation"),
        integ("e2", "JATS", "ambiguous_or_cannot_decide"),
        integ("e2", "PDF_DOCLING", "ambiguous_or_cannot_decide"),
    ]
    rows[3] = row(
        "a", "e2", "PDF_DOCLING", "incorrect"
    )  # PDF e2 is a frozen incorrect that is ambiguous
    return rows, ig


def test_derive_credits_only_fsl_and_ambiguous_on_request():
    rows, ig = toy()
    cons = audit.derive(rows, ig, "incorrect")
    opt = audit.derive(rows, ig, "correct")
    assert [r["stage_c_status"] for r in cons] == ["correct", "correct", "incorrect", "incorrect"]
    assert [r["stage_c_status"] for r in opt] == ["correct", "correct", "correct", "correct"]
    check = audit.verify_unrelated(rows, cons, ig)
    assert (
        check["changed_observations"] == 1
        and check["all_changed_are_credited_fsl"]
        and check["changes_in_any_other_column"] == 0
    )


def test_ambiguous_extreme_bounds_match_hand_enumeration():
    rows, ig = toy()
    # pairs: e1 (JATS credited->1, PDF 1) d=0 ; e2 (JATS amb, PDF amb) d in {-1,0,0,+1}; question mean over 2 pairs
    b = audit.bound_assignments(rows, ig)
    assert b["lower_exact"] == float(Fraction(-1, 2)) and b["upper_exact"] == float(Fraction(1, 2))
    assert b["ambiguous_cells_in_evaluable_rewrite_pairs"] == 2


def test_extreme_rows_assign_representations_oppositely():
    rows, ig = toy()
    low = audit.extreme_rows(rows, ig, "low")
    amb = [(r["condition"], r["stage_c_status"]) for r in low if r["ext_id"] == "e2"]
    assert ("JATS", "incorrect") in amb and ("PDF_DOCLING", "correct") in amb


def test_minimum_changes_greedy_is_optimal_and_reports_impossible():
    assert orig.best_flips([1, 1, 1, 1], 3) == 3
    assert orig.best_flips([2, 1, 1, -1, 0], 3) == 2
    assert orig.best_flips([1, 1], 5) is None
    assert orig.best_flips([1], 0) == 0


def test_text_normalization_and_exact_window():
    assert mech.norm("inclu­ sion criteria") == mech.norm("inclusion criteria")
    assert mech.norm("p−value") == mech.norm("p-value")
    w = mech.window(
        "Seventy-six samples met the inclu­sion criteria in 2021.",
        mech.norm("inclusion criteria"),
        5,
    )
    assert w is not None and "criteria" in w


def test_rd_on_pairs():
    pairs = {"i1": ("P1", 1, 0, {}, {}), "i2": ("P2", 0, 0, {}, {}), "i3": ("P3", 0, 1, {}, {})}
    assert orig.rd(pairs) == Fraction(0)
    pairs.pop("i3")
    assert orig.rd(pairs) == Fraction(1, 2)


def test_histogram_bins_count_every_unit_once():
    v = [1, 32, 33, 384, 385, 5000]
    h = index.hist(v)
    assert sum(h.values()) == len(v) and h["384-512"] == 1 and h["4096-inf"] == 1
