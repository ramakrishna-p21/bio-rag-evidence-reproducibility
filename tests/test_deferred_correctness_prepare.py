import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "extensions"))

import deferred_correctness_prepare


def row(**kw):
    base = {
        "stage_c_group": "",
        "stage_c_status": "correct",
        "stage_c_basis": "deterministic",
        "stage_c_reason": "",
        "stage_b_group": "",
        "stage_b_status": "",
        "stage_b_basis": "",
    }
    return {**base, **kw}


def test_reuse_changes_only_open_and_pending_rows_on_exact_keys():
    rows = [
        row(stage_c_group="c1", stage_c_status="non_evaluable", stage_c_basis=""),
        row(stage_c_group="c1", stage_c_status="correct", stage_c_basis="reused_adjudication"),
        row(stage_c_group="c2", stage_c_status="non_evaluable", stage_c_basis=""),
        row(stage_b_group="b1", stage_b_status="pending_review"),
        row(stage_b_group="b2", stage_b_status="pending_review"),
        row(stage_b_group="b3", stage_b_status="pending_review"),
        row(stage_b_group="b1", stage_b_status="delivered", stage_b_basis="reused_exact_context"),
    ]
    out = deferred_correctness_prepare.apply_reuse(
        rows,
        {"c1": "incorrect"},
        {"b1": "not_delivered"},
        {"k2": "delivered"},
        {"b2": "k2", "b3": ""},
    )
    assert [r["stage_c_status"] for r in out[:3]] == ["incorrect", "correct", "non_evaluable"]
    assert [r["stage_b_status"] for r in out[3:]] == [
        "not_delivered",
        "delivered",
        "pending_review",
        "delivered",
    ]
    assert rows[0]["stage_c_status"] == "non_evaluable"


def test_conflicting_judgments_are_dropped():
    assert deferred_correctness_prepare.consistent(
        [("a", "x"), ("a", "y"), ("b", "x"), ("", "x")]
    ) == {"b": "x"}


def test_paired_subsets_are_deterministic_nested_and_cover_publications():
    paper = {f"i{n}": f"P{n % 5}" for n in range(23)}
    one, two = (
        deferred_correctness_prepare.paired_subset(paper, 1),
        deferred_correctness_prepare.paired_subset(paper, 2),
    )
    assert one == deferred_correctness_prepare.paired_subset(paper, 1)
    assert set(one) < set(two)
    assert len(one) == 5 and {paper[i] for i in one} == set(paper.values())


def test_batches_never_split_an_item_and_lose_nothing():
    entries = [{"item_id": f"i{n % 9}", "group": f"g{n}"} for n in range(60)]
    out = deferred_correctness_prepare.batches(entries, size=20)
    assert sorted(e["group"] for b in out for e in b) == sorted(e["group"] for e in entries)
    items = [{e["item_id"] for e in b} for b in out]
    assert sum(map(len, items)) == 9 and all(len(b) <= 20 for b in out)


def test_leak_pattern():
    for text in (
        "closed_book",
        "scope_robustness",
        "PDF_DOCLING",
        "obs_" + "a" * 20,
        "drv_" + "0" * 20,
    ):
        assert deferred_correctness_prepare.LEAKS.search(text)
    assert not deferred_correctness_prepare.LEAKS.search(
        "c_" + "a" * 24 + " the observed answer was not provided"
    )


def test_section_is_verbatim_up_to_the_next_peer():
    text = "## A\nx\n### sub\ny\n## B\nz"
    assert deferred_correctness_prepare.section(text, "## A") == "## A\nx\n### sub\ny"
