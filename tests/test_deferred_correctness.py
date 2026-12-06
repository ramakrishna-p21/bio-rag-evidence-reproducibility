import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "extensions"))
import deferred_correctness as c


def test_collisions_only_on_exact_keys():
    history = {"c_a": [("M1", "non_evaluable")]}
    assert c.collisions(history, {"c_a": "correct", "c_b": "incorrect"}) == [
        ("c_a", [("M1", "non_evaluable")], "correct")
    ]


def test_estimate_complete_cases_and_bounds():
    rows = [("P1", 1, 0), ("P1", 1, 1), ("P2", 0, 1), ("P2", None, 1)]
    out = c.estimate(rows, (1, -1), resamples=200)
    assert (out["planned"], out["complete"]) == (4, 3)
    assert out["estimate"] == 0
    assert out["publication_weighted"] == (0.5 - 1) / 2
    assert (out["bound_low"], out["bound_high"]) == (-0.25, 0.0)


def test_typed_identity_keeps_shape_and_excludes_abstention():
    r = {"status": "completed", "parse_status": "parsed", "abstained": False, "answer": ["a  b"]}
    assert c.typed_identity(r) == c.typed_identity({**r, "answer": ["a b"]})
    assert c.typed_identity(r) != c.typed_identity({**r, "answer": "a b"})
    assert c.typed_identity({**r, "abstained": True}) is None


def _rows():
    base = {
        "arm": "closed_book",
        "item_id": "q",
        "paper_id": "P",
        "answer_class": "x",
        "representation": "",
        "repeat": "1",
        "observation_key": "o",
        "stage_c_group": "g",
        "stage_c_status": "non_evaluable",
        "stage_c_basis": "",
        "stage_c_reason": "w",
    }
    return [base], {"PKT-A": {"status": "correct"}}, {"PKT-A": {"group": "g"}}


def test_conflicting_group_is_held_until_resolved(monkeypatch):
    monkeypatch.setattr(c, "private", lambda: {"amended": [], "supplement": ["PKT-A"], "named": []})
    rows, final, keys = _rows()
    held = {"PKT-A": "non_evaluable"}
    assert c.integrate_rows(rows, final, keys, held, {})[0]["correctness"] == "held_conflict"
    carried = c.integrate_rows(rows, final, keys, held, {"PKT-A": "carry_historical"})
    assert carried[0]["correctness"] == "non_evaluable"
    applied = c.integrate_rows(rows, final, keys, held, {"PKT-A": "apply_deferred_judgment"})
    assert applied[0]["correctness"] == "correct" and applied[0]["supplement_dependent"]


def test_amendment_changes_only_the_named_packet_and_checks_the_previous_label():
    rows = [
        {"packet_id": "PKT-B", "correctness": "incorrect", "basis": "x"},
        {"packet_id": "PKT-C", "correctness": "incorrect", "basis": "x"},
    ]
    out = c.effective_rows(rows, {"PKT-B": ("incorrect", "non_evaluable")})
    assert [r["correctness"] for r in out] == ["non_evaluable", "incorrect"]
    with pytest.raises(SystemExit):
        c.effective_rows(rows, {"PKT-B": ("correct", "non_evaluable")})
    with pytest.raises(SystemExit):
        c.effective_rows(rows, {"PKT-D": ("incorrect", "non_evaluable")})
