"""reformulation sensitivity: unresolved-evidence bounds, audit helpers."""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "extensions"))
spec = importlib.util.spec_from_file_location(
    "reformulation_bounds", ROOT / "extensions" / "reformulation_bounds.py"
)
reformulation_bounds = importlib.util.module_from_spec(spec)
sys.modules["reformulation_bounds"] = reformulation_bounds
spec.loader.exec_module(reformulation_bounds)


def obs(item, ext, cond, b, variant="rewrite", c="correct"):
    return {
        "item_id": item,
        "paper_id": "P" + item,
        "answer_class": "quantitative_value",
        "ext_id": ext,
        "condition": cond,
        "variant": variant,
        "stage_b_status": b,
        "stage_c_status": c,
    }


def world():
    rows = []
    for item in ("a", "b"):
        rows += [
            obs(item, f"{item}0", "JATS", "delivered", "original"),
            obs(item, f"{item}0", "PDF_DOCLING", "delivered", "original"),
        ]
    # question a: wording 1 JATS unresolved / PDF delivered; wording 2 both delivered
    rows += [
        obs("a", "a1", "JATS", "unresolved"),
        obs("a", "a1", "PDF_DOCLING", "delivered"),
        obs("a", "a2", "JATS", "delivered"),
        obs("a", "a2", "PDF_DOCLING", "delivered"),
    ]
    # question b: wording 1 JATS delivered / PDF unresolved; wording 2 both not delivered
    rows += [
        obs("b", "b1", "JATS", "delivered"),
        obs("b", "b1", "PDF_DOCLING", "unresolved"),
        obs("b", "b2", "JATS", "not_delivered"),
        obs("b", "b2", "PDF_DOCLING", "not_delivered"),
    ]
    return rows


def test_complete_case_drops_pairs_with_unresolved_either_arm():
    r = reformulation_bounds.independent_diff(world(), None)
    assert r["pairs"] == 2 and r["mean"] == 0.0


def test_extreme_bounds_use_all_pairs_and_opposite_imputations():
    lo = reformulation_bounds.independent_diff(
        world(), reformulation_bounds.SCENARIOS["extreme_lower_bound"]
    )
    hi = reformulation_bounds.independent_diff(
        world(), reformulation_bounds.SCENARIOS["extreme_upper_bound"]
    )
    assert lo["pairs"] == hi["pairs"] == 4
    # lower: a1 = 0-1 = -1 -> q a = -1/2 ; b1 = 1-1 = 0 -> q b = 0 ; mean -0.25
    assert lo["mean"] == -0.25
    # upper: a1 = 1-1 = 0 -> q a = 0 ; b1 = 1-0 = +1 -> q b = +1/2 ; mean +0.25
    assert hi["mean"] == 0.25
    for name in ("common_unresolved_as_delivered", "common_unresolved_as_not_delivered"):
        mid = reformulation_bounds.independent_diff(world(), reformulation_bounds.SCENARIOS[name])[
            "mean"
        ]
        assert lo["mean"] <= mid <= hi["mean"]


def test_impute_matches_independent_and_leaves_known_values():
    rows = world()
    out = reformulation_bounds.impute(rows, reformulation_bounds.SCENARIOS["extreme_lower_bound"])
    assert all(r["stage_b_status"] != "unresolved" for r in out)
    assert [r["stage_b_status"] for r in rows].count("unresolved") == 2  # input untouched
    assert (
        next(r for r in out if r["ext_id"] == "a1" and r["condition"] == "JATS")["stage_b_status"]
        == "not_delivered"
    )
    assert (
        next(r for r in out if r["ext_id"] == "b1" and r["condition"] == "PDF_DOCLING")[
            "stage_b_status"
        ]
        == "delivered"
    )


def test_evaluability_flags_zero_pair_questions():
    rows = [
        obs("z", "z1", "JATS", "unresolved"),
        obs("z", "z1", "PDF_DOCLING", "delivered"),
        obs("z", "z0", "JATS", "delivered", "original"),
        obs("z", "z0", "PDF_DOCLING", "delivered", "original"),
    ]
    (q,) = reformulation_bounds.per_question_evaluability(rows)
    assert q["zero_evaluable_evidence_pairs"] and not q["zero_evaluable_correct_pairs"]
    assert q["JATS_evidence_unresolved"] == 1


def test_category_never_calls_unresolved_bearing_question_stable():
    assert reformulation_bounds.category((5, 0, 0)) == "all_delivered"
    assert reformulation_bounds.category((5, 0, 2)) == "all_evaluable_delivered_with_unresolved"
    assert reformulation_bounds.category((0, 0, 3)) == "all_unresolved"
    assert reformulation_bounds.category((2, 3, 1)).startswith("mixed")


def test_clean_abstention_requires_bare_null_answer():
    def info(raw, answer=None, abstained=True):
        return {
            "raw": raw,
            "answer": answer,
            "result": {"abstained": abstained, "parse_status": "parsed"},
        }

    assert reformulation_bounds.clean_abstention(info('{"answer": null, "abstained": true}'))
    assert not reformulation_bounds.clean_abstention(
        info('{"answer": ["12"], "abstained": true}', ["12"])
    )
    assert not reformulation_bounds.clean_abstention(
        info('The value is 12. {"answer": null, "abstained": true}')
    )
    assert not reformulation_bounds.clean_abstention(
        info('{"answer": null, "abstained": true, "note": "x"}')
    )
