"""reformulation integration: strict decision integration refuses anything but the exact pending groups."""

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "extensions"))
spec = importlib.util.spec_from_file_location(
    "reformulation_integration", ROOT / "extensions" / "reformulation_integration.py"
)
reformulation_integration = importlib.util.module_from_spec(spec)
sys.modules["reformulation_integration"] = reformulation_integration
spec.loader.exec_module(reformulation_integration)


def row(n, b="pending_review", bb="", c="correct", cb="deterministic", cg=""):
    return {
        "ext_id": f"x{n}",
        "condition": "JATS",
        "stage_b_group": f"b{n}",
        "stage_b_status": b,
        "stage_b_basis": bb,
        "stage_c_group": cg,
        "stage_c_status": c,
        "stage_c_basis": cb,
        "stage_c_reason": "",
        "answer": "a",
    }


def rows():
    return [
        row(1),
        row(2, b="delivered", bb="reused_exact_context"),
        row(3, b="not_in_subset", c="non_evaluable", cb="", cg="c3"),
    ]


def bd(group="b1", status="delivered", note="n"):
    return {"packet_id": "B1", "group": group, "status": status, "note": note}


def cd(group="c3", status="incorrect", note="r"):
    return {"packet_id": "C1", "group": group, "status": status, "rationale": note}


def test_exact_decisions_apply_and_keep_prior_judgments():
    base = rows()
    combined = reformulation_integration.combine_decisions([bd()], [cd()], base)
    final = reformulation_integration.apply_strict(base, combined)
    assert reformulation_integration.check_immutable(base, final) == 3
    assert (final[0]["stage_b_status"], final[0]["stage_b_basis"]) == (
        "delivered",
        "researcher_decision",
    )
    assert (final[1]["stage_b_status"], final[1]["stage_b_basis"]) == (
        "delivered",
        "reused_exact_context",
    )
    assert (final[2]["stage_c_status"], final[2]["stage_c_reason"]) == (
        "incorrect",
        "adjudicated_incorrect",
    )
    assert base[0]["stage_b_status"] == "pending_review"  # input untouched


@pytest.mark.parametrize(
    ("b", "c", "message"),
    [
        ([], [cd()], "missing"),
        ([bd(), bd()], [cd()], "duplicate"),
        ([bd(), bd("b9")], [cd()], "unknown"),
        ([bd("b2")], [cd()], "unknown"),  # already judged: never overwritten
        ([bd(status="correct")], [cd()], "invalid status"),
        ([bd(status="")], [cd()], "invalid status"),
        ([bd()], [cd(status="delivered")], "invalid status"),
        ([bd(note=" ")], [cd()], "empty rationale"),
        ([bd()], [cd("b1")], "unknown"),  # cross-stage key
        ([bd()], [], "missing"),
    ],
)
def test_integration_refuses_defective_decisions(b, c, message):
    with pytest.raises(SystemExit, match=message):
        reformulation_integration.combine_decisions(b, c, rows())


def test_a_key_pending_in_both_stages_is_refused():
    both = rows()
    both[0]["stage_c_status"], both[0]["stage_c_basis"], both[0]["stage_c_group"] = (
        "non_evaluable",
        "",
        "b1",
    )
    with pytest.raises(SystemExit, match="both stages"):
        reformulation_integration.combine_decisions([bd()], [cd()], both)


def test_overwrite_and_identity_change_are_refused():
    base = rows()
    forged = [
        {"stage": "B", "packet_id": "B1", "group": "b2", "status": "delivered", "rationale": "x"}
    ]
    with pytest.raises(SystemExit, match="overwrite"):
        reformulation_integration.apply_strict(
            base, forged + reformulation_integration.combine_decisions([bd()], [cd()], base)
        )
    final = reformulation_integration.apply_strict(
        base, reformulation_integration.combine_decisions([bd()], [cd()], base)
    )
    final[0]["answer"] = "changed"
    with pytest.raises(SystemExit, match="immutable"):
        reformulation_integration.check_immutable(base, final)
