"""Synthetic checks of the splitting-intervention control gate, reuse rule and estimands."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "extensions"))

import splitting_answers as answers
import splitting_correctness as correctness

ORIGINAL = {
    "observation_key": "obs_a",
    "rendered_sha256": "r",
    "input_token_ids_sha256": "i",
    "raw": '{"answer": 1, "abstained": false}',
    "parse_status": "parsed",
    "answer": 1,
    "abstained": False,
    "output_token_ids_sha256": "o",
}


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.mark.parametrize(
    ("change", "fields"),
    [
        ({}, []),
        ({"raw": ORIGINAL["raw"] + " "}, ["raw"]),
        ({"answer": 1.0}, ["answer"]),
        ({"abstained": True}, ["abstained"]),
        ({"input_token_ids_sha256": "x"}, ["input_token_ids_sha256"]),
    ],
)
def test_control_gate_requires_exact_reproduction(tmp_path, change, fields):
    write(tmp_path / "k.json", {**ORIGINAL, **change})
    report = answers.compare_controls({"k": ORIGINAL}, tmp_path)
    assert report["passed"] is not bool(fields)
    assert [f for m in report["mismatches"] for f in m["fields"]] == fields


def test_missing_control_fails_and_output_token_difference_is_only_reported(tmp_path):
    write(tmp_path / "k.json", {**ORIGINAL, "output_token_ids_sha256": "other"})
    report = answers.compare_controls({"k": ORIGINAL, "m": ORIGINAL}, tmp_path)
    assert not report["passed"] and report["missing"] == ["m"]
    assert report["output_token_id_differences_reported_only"] == ["k"]


def test_only_out_of_memory_is_retried(tmp_path):
    write(tmp_path / "failures/a.1.json", {"observation_key": "a", "kind": "out_of_memory"})
    assert answers.blocked_failures(tmp_path) == []
    write(tmp_path / "failures/b.1.json", {"observation_key": "b", "kind": "unclassified_error"})
    assert answers.blocked_failures(tmp_path) == ["b.1.json"]


def past(status, eligible=True):
    return {"status": status, "eligible": eligible}


def test_reuse_needs_agreement_and_an_eligible_judgment():
    assert correctness.settle([]) == ("new_review", "")
    assert correctness.settle([past("correct"), past("correct", False)]) == (
        "reused_judgment",
        "correct",
    )
    assert correctness.settle([past("non_evaluable")]) == ("reused_judgment", "non_evaluable")
    assert correctness.settle([past("correct", False)]) == ("new_review", "")
    assert correctness.settle([past("correct"), past("non_evaluable")]) == ("held_conflict", "")
    assert correctness.settle([past("correct"), past("incorrect", False)]) == ("held_conflict", "")


def test_decisions_must_cover_exactly_the_open_groups():
    rows = [
        {"group": "g", "basis": "new_review", "status": ""},
        {"group": "", "basis": "deterministic", "status": "correct"},
    ]
    entry = {"packet_id": "SC-0001", "group": "g", "status": "incorrect", "rationale": "C1"}
    applied = correctness.apply_decisions(rows, [entry], [])
    assert [(r["status"], r["packet_id"], r["decision_rationale"]) for r in applied] == [
        ("incorrect", "SC-0001", "C1"),
        ("correct", "", ""),
    ]
    for bad in ([], [entry, entry], [{**entry, "status": ""}], [{**entry, "rationale": " "}]):
        with pytest.raises(SystemExit):
            correctness.apply_decisions(rows, bad, [])
    with pytest.raises(SystemExit):
        correctness.apply_decisions(rows, [entry], [{**entry, "group": "h"}])


def row(item, rep, original, intervention, shared=False, paper=None):
    return {
        "item_id": item,
        "paper_id": paper or item,
        "representation": rep,
        "shared": shared,
        "input_changed": not shared,
        "original_status": original,
        "intervention_status": intervention,
        "original_delivery": "delivered",
        "intervention_delivery": "delivered",
    }


def test_paired_change_four_cell_set_and_missingness():
    j, p = correctness.REPS
    rows = [
        row("a", j, "incorrect", "correct"),
        row("a", p, "correct", "correct"),
        row("b", j, "correct", "correct"),
        row("b", p, "correct", "incorrect"),
        row("c", j, "non_evaluable", "non_evaluable", shared=True),
        row("c", p, "correct", "correct"),
        row("d", j, "correct", "missing"),
        row("d", p, "correct", "correct"),
    ]
    out = correctness.analyse_rows(rows)
    within = out["within"][0]
    assert (within["planned"], within["complete"], within["excluded_missing"]) == (4, 2, 1)
    assert within["estimate"] == 0.5
    assert (within["bound_low"], within["bound_high"]) == (
        pytest.approx(1 / 3),
    ) * 2  # shared unknown
    change = out["contrast"][-1]
    assert (change["complete"], change["estimate"]) == (2, 1.0)
    transitions = out["transitions"][0]
    assert (
        transitions["recovered"],
        transitions["unresolved_transition"],
        transitions["missing_transition"],
    ) == (1, 1, 1)
    marginal = next(
        r for r in out["rates"] if r["representation"] == j and r["condition"] == "original"
    )
    assert (marginal["complete"], marginal["estimate"]) == (3, pytest.approx(2 / 3))


def package_with(tmp_path, files, listed):
    """A synthetic package: `files` are written, `listed` are named in its manifest."""
    import hashlib

    lines = []
    for name, body in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(body)
    for name, body in listed.items():
        lines.append(f"{hashlib.sha256(body).hexdigest()}  ./{name}\n")
    (tmp_path / "SHA256SUMS").write_text("".join(lines))
    return tmp_path


@pytest.mark.parametrize("name", correctness.RUNNER_LAYOUTS)
def test_runner_identity_accepts_either_package_layout(tmp_path, name):
    import hashlib

    body = b"runner"
    package = package_with(tmp_path, {name: body}, {name: body})
    assert correctness.package_runner_sha256(package) == hashlib.sha256(body).hexdigest()


def test_runner_identity_fails_closed(tmp_path):
    old, new = correctness.RUNNER_LAYOUTS
    cases = {
        "missing": ({}, {}),
        "unlisted": ({old: b"a"}, {}),
        "wrong digest": ({old: b"a"}, {old: b"b"}),
        "ambiguous": ({old: b"a", new: b"a"}, {old: b"a", new: b"a"}),
    }
    for label, (files, listed) in cases.items():
        folder = tmp_path / label.replace(" ", "_")
        folder.mkdir()
        with pytest.raises(SystemExit):
            correctness.package_runner_sha256(package_with(folder, files, listed))
