"""Batch ingestion checks on synthetic records. The official validator has its own tests."""

import copy

import pytest
import splitting_delivery_ingest as ingest

AUTHORIZED, APPROVED = "2026-01-01T00:00:00Z", "2026-01-02T00:00:00Z"


def batch():
    queue = [{"handle": h} for h in ("I0001", "I0002")]
    blank = {"handle": None, "status": None, "rationale": None, "at_utc": None}
    template = [{**blank, "handle": q["handle"]} for q in queue]
    approved = [
        {**t, "status": s, "rationale": "r", "at_utc": "2026-01-01T12:00:00Z"}
        for t, s in zip(template, ("delivered", "not_delivered"), strict=True)
    ]
    proposals = [{**a, "at_utc": None} for a in approved]
    return approved, proposals, queue, template


def check(approved, proposals, queue, template, expected=None, approved_utc=APPROVED):
    expected = expected or {"delivered": 1, "not_delivered": 1, "unresolved": 0}
    ingest.check_shape(approved, proposals, queue, template, expected, AUTHORIZED, approved_utc, [])


def test_consistent_batch_passes():
    check(*batch())


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda a, p, q, t: a.pop(), "once each"),
        (lambda a, p, q, t: a.reverse(), "same order"),
        (lambda a, p, q, t: a[0].update(extra=1), "template fields"),
        (lambda a, p, q, t: a[0].update(status="not_delivered"), "equals proposed"),
        (lambda a, p, q, t: a[0].update(rationale="changed"), "equals proposed"),
        (lambda a, p, q, t: a[0].update(at_utc="2025-12-31T00:00:00Z"), "after authorization"),
        (lambda a, p, q, t: a[0].update(at_utc=None), "not a UTC timestamp"),
    ],
)
def test_defects_stop_ingestion(change, message):
    rows = copy.deepcopy(batch())
    change(*rows)
    with pytest.raises(SystemExit, match=message):
        check(*rows)


def test_count_discrepancy_stops():
    with pytest.raises(SystemExit, match="expected counts"):
        check(*batch(), expected={"delivered": 2, "not_delivered": 0, "unresolved": 0})


def test_ingest_writes_nothing_when_authorization_is_missing(tmp_path):
    for name in ("a.json", "p.json", "n.md"):
        (tmp_path / name).write_text("[]")
    out = tmp_path / "out"
    with pytest.raises(FileNotFoundError):
        ingest.main(
            [
                "ingest",
                "--batch",
                "batch_01",
                "--out",
                str(out),
                "--approved",
                str(tmp_path / "a.json"),
                "--proposals",
                str(tmp_path / "p.json"),
                "--notes",
                str(tmp_path / "n.md"),
                "--approved-utc",
                APPROVED,
                "--statement",
                "s",
                "--expect",
                "delivered=0",
            ]
        )
    assert not out.exists()


def corrected_pair():
    old = [
        {
            "handle": "I0001",
            "reason": "partial_components",
            "at_utc": "a",
            "rationale": "r",
            "missing_components": [
                {"set_index": 0, "component_index": 1, "reason": "absent_in_context"}
            ],
        },
        {
            "handle": "I0002",
            "reason": None,
            "at_utc": "a",
            "rationale": "r",
            "missing_components": [],
        },
    ]
    new = copy.deepcopy(old)
    new[0].update(
        reason="absent_in_context",
        at_utc="b",
        missing_components=[{"set_index": 0, "component_index": 1}],
    )
    return old, new


def test_only_the_approved_correction_is_accepted():
    ingest.corrections(*corrected_pair(), ["I0001"], [], "x")


@pytest.mark.parametrize(
    "change",
    [
        lambda n: n[0].update(rationale="other"),
        lambda n: n[1].update(rationale="other"),
        lambda n: n[0]["missing_components"][0].update(component_index=2),
    ],
)
def test_any_other_change_stops(change):
    old, new = corrected_pair()
    change(new)
    with pytest.raises(SystemExit):
        ingest.corrections(old, new, ["I0001"], [], "x")


@pytest.mark.parametrize(
    "row",
    [
        {
            "status": "not_delivered",
            "reason": "partial_components",
            "missing_components": [],
            "unresolved_reason": None,
        },
        {
            "status": "not_delivered",
            "reason": "absent_in_context",
            "missing_components": [{"set_index": 0, "component_index": 0, "reason": "x"}],
            "unresolved_reason": None,
        },
        {
            "status": "unresolved",
            "reason": None,
            "missing_components": [],
            "unresolved_reason": " ",
        },
        {
            "status": "delivered",
            "reason": "absent_in_context",
            "missing_components": [],
            "unresolved_reason": None,
        },
    ],
)
def test_record_format_defects_stop(row):
    with pytest.raises(SystemExit):
        ingest.check_fields([{"handle": "I0001", **row}], [], "x")
