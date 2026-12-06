"""Delivery analysis on synthetic observations, compared with the independent recomputation."""

import csv
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "extensions"))

import alternative_delivery_analysis as analysis
import alternative_delivery_verify as verify
import pytest

ARM = "chunk_robustness"


def observations(seed=1, questions=24):
    draw = random.Random(seed)
    rows = []
    for n in range(questions):
        for rep in analysis.REPS:
            rows.append(
                {
                    "item_id": f"item{n:02d}",
                    "paper_id": f"paper{n % 6}",
                    "representation": rep,
                    "delivery_status": draw.choice(analysis.STATUSES),
                    "confirmatory_delivery_status": draw.choice(analysis.STATUSES),
                    "correctness": draw.choice(analysis.CORRECTNESS),
                    "confirmatory_correctness": draw.choice(analysis.CORRECTNESS),
                }
            )
    return rows


def long_form(rows):
    return [
        {
            "config": config,
            "rep": r["representation"],
            "item": r["item_id"],
            "paper": r["paper_id"],
            "delivery": analysis.status_of(r, config),
            "correctness": analysis.correctness_of(r, config),
        }
        for r in rows
        for config in (analysis.BASE, ARM)
    ]


def test_analysis_agrees_with_the_independent_recomputation():
    rows = observations()
    result = analysis.core(rows, ARM)
    same = verify.Compare()
    verify.check(long_form(rows), result, ARM, same, "synthetic")
    assert same.values > 500
    assert not same.failed
    checks = analysis.delivery.deferred_correctness_prepare.Checks()
    analysis.consistency(result, ARM, "synthetic", checks)


def test_the_recomputation_detects_a_changed_estimate():
    rows = observations(seed=2)
    result = analysis.core(rows, ARM)
    result["within_change"][0]["estimate"] += 0.01
    same = verify.Compare()
    verify.check(long_form(rows), result, ARM, same, "synthetic")
    assert len(same.failed) == 1


@pytest.mark.parametrize(
    "before, after, kind",
    [
        ("correct", "incorrect", "lost"),
        ("incorrect", "correct", "gained"),
        ("correct", "non_evaluable", "unknown_transition"),
    ],
)
def test_correctness_transitions(before, after, kind):
    assert analysis.correctness_kind(before, after) == kind


FULL = analysis.delivery.FULL_CORPUS


def full_corpus_row(item, rep, base, status, included=4, designated=2, reused=False, paper=None):
    return {
        "item_id": item,
        "paper_id": paper or f"paper{item[-1]}",
        "representation": rep,
        "delivery_status": status,
        "confirmatory_delivery_status": base,
        "delivery_basis": "reused_identical_content" if reused else analysis.delivery.NEW,
        "context_identical_to_confirmatory": "True" if reused else "False",
        "correctness": "correct",
        "confirmatory_correctness": "incorrect",
        "included_chunks": included,
        "designated_paper_chunks": designated,
    }


def test_a_reused_unresolved_label_is_one_unknown_in_both_configurations():
    rows = [
        full_corpus_row(f"item{n}", rep, "unresolved", "unresolved", reused=True)
        for n in range(3)
        for rep in analysis.REPS
    ] + [
        full_corpus_row("item3", rep, "delivered", "delivered", reused=True)
        for rep in analysis.REPS
    ]
    result = analysis.core(rows, FULL)
    for w in result["within_change"]:
        assert (w["bound_low"], w["bound_high"], w["complete"]) == (0, 0, 1)
        assert (w["unconstrained_bound_low"], w["unconstrained_bound_high"]) == (-0.75, 0.75)
    change = result["change_in_representation_difference"]
    assert (change["bound_low"], change["bound_high"]) == (0, 0)
    assert (change["unconstrained_bound_low"], change["unconstrained_bound_high"]) == (-1.5, 1.5)
    # the two representations remain separate unknowns
    for d in [d for d in result["representation_difference"] if d["population"] == "own_pairs"]:
        assert (d["bound_low"], d["bound_high"]) == (-0.75, 0.75)


def test_a_new_unresolved_judgment_is_not_shared():
    rows = [
        full_corpus_row(item, rep, status, status)
        for item, status in (("item1", "unresolved"), ("item2", "delivered"))
        for rep in analysis.REPS
    ]
    w = analysis.core(rows, FULL)["within_change"][0]
    assert (w["bound_low"], w["bound_high"]) == (-0.5, 0.5)


def test_wrong_paper_separation_and_chunk_share():
    statuses = [
        ("not_delivered", 0),
        ("not_delivered", 1),
        ("not_delivered", 4),
        ("delivered", 4),
        ("unresolved", 1),
    ]
    rows = [
        full_corpus_row(f"item{n}", rep, "delivered", status, designated=own)
        for n, (status, own) in enumerate(statuses)
        for rep in analysis.REPS
    ]
    rows[0]["included_chunks"], rows[0]["designated_paper_chunks"] = 0, 0
    w = analysis.wrong_paper(rows)[0]
    assert (w["not_delivered"], w["wrong_paper"], w["within_paper"], w["unresolved"]) == (
        3,
        1,
        2,
        1,
    )
    assert w["estimate"] == pytest.approx(1 / 3)
    assert (w["bound_low"], w["bound_high"]) == (pytest.approx(1 / 4), pytest.approx(1 / 3))
    context, chunk = analysis.chunk_share(rows)[:2]
    assert (context["empty_contexts"], context["planned"], chunk["planned"]) == (1, 4, 16)
    assert context["estimate"] == pytest.approx((0.25 + 1 + 1 + 0.25) / 4)
    assert chunk["estimate"] == pytest.approx(10 / 16)


def full_corpus_observations(seed=3, questions=24):
    draw = random.Random(seed)
    rows = []
    for n in range(questions):
        for rep in analysis.REPS:
            reused = draw.random() < 0.4
            base = draw.choice(analysis.STATUSES)
            status = base if reused else draw.choice(analysis.STATUSES)
            included = draw.randint(1, 5)
            designated = draw.randint(0 if status == "not_delivered" else 1, included)
            rows.append(
                full_corpus_row(
                    f"item{n:02d}", rep, base, status, included, designated, reused, f"paper{n % 6}"
                )
            )
    # the source-inconsistent item must leave every estimand
    for r in rows[:2]:
        r["item_id"] = analysis.EXCLUDED
    return rows


def full_corpus_long_form(rows):
    return [
        {
            "config": config,
            "rep": r["representation"],
            "item": r["item_id"],
            "paper": r["paper_id"],
            "delivery": analysis.status_of(r, config),
            "correctness": analysis.correctness_of(r, config),
            "reused": r["delivery_basis"] in analysis.delivery.REUSED,
            "included": r["included_chunks"],
            "designated": r["designated_paper_chunks"],
        }
        for r in rows
        for config in (analysis.BASE, FULL)
    ]


@pytest.mark.parametrize("excluded", [False, True])
def test_full_corpus_analysis_agrees_with_the_independent_recomputation(excluded):
    rows = full_corpus_observations()
    if excluded:
        rows = [r for r in rows if r["item_id"] != analysis.EXCLUDED]
    result = analysis.core(rows, FULL)
    assert result["questions"] == (23 if excluded else 24)
    assert all(w["observations"] == result["questions"] for w in result["wrong_paper"])
    assert all(s["observations"] == result["questions"] for s in result["designated_chunk_share"])
    same = verify.Compare()
    verify.check(full_corpus_long_form(rows), result, FULL, same, "synthetic")
    assert not same.failed
    analysis.consistency(
        result, FULL, "synthetic", analysis.delivery.deferred_correctness_prepare.Checks()
    )


@pytest.mark.parametrize(
    "key, field",
    [
        ("wrong_paper", "bound_low"),
        ("designated_chunk_share", "estimate"),
        ("within_change", "bound_high"),
    ],
)
def test_the_recomputation_detects_changed_full_corpus_values(key, field):
    rows = full_corpus_observations(seed=4)
    result = analysis.core(rows, FULL)
    result[key][0][field] += 0.01
    same = verify.Compare()
    verify.check(full_corpus_long_form(rows), result, FULL, same, "synthetic")
    assert len(same.failed) == 1


def test_declared_label_bases_are_required():
    new, old = analysis.delivery.WORKLOAD[FULL][1], analysis.delivery.WORKLOAD[FULL][0]
    rows = [
        full_corpus_row("item1", "JATS", "delivered", "delivered", reused=n < old)
        for n in range(old + new)
    ]
    analysis.labels_have_declared_basis(
        rows, FULL, analysis.delivery.deferred_correctness_prepare.Checks()
    )
    for spoil in ({"delivery_status": "unresolved"}, {"delivery_basis": analysis.delivery.NEW}):
        changed = [{**rows[0], **spoil}, *rows[1:]]
        with pytest.raises(SystemExit):
            analysis.labels_have_declared_basis(
                changed, FULL, analysis.delivery.deferred_correctness_prepare.Checks()
            )


def fixture_files(root, rows, spoil_reused_context=False):
    """A synthetic private folder, frozen contexts, chunk records and published tables."""

    def put(name, text):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def table(name, values):
        path = put(name, "")
        with open(path, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, list(values[0]))
            writer.writeheader()
            writer.writerows(values)

    records, chunk_lines, ids = [], [], []
    for r in rows:
        reused = r["delivery_basis"] in analysis.delivery.REUSED
        for config in (analysis.BASE, FULL):
            own = []
            tag = f"{r['item_id']}-{r['representation']}-{'same' if reused else config}"
            counts = (r["designated_paper_chunks"], r["included_chunks"])
            for n in range(counts[1]):
                chunk = f"{tag}-{config}-{n}"
                paper = r["paper_id"] if n < counts[0] else "elsewhere"
                ids.append(chunk)
                chunk_lines.append(
                    json.dumps(
                        {
                            "configuration": config,
                            "rendered_text": f"{tag}-{n}",
                            "input": {"paper_id": paper},
                        }
                    )
                )
                own.append(chunk)
            name = f"contexts/{tag}-{config}.json"
            path = put(name, json.dumps({"included_chunk_ids": own}))
            text = tag + ("changed" if spoil_reused_context and reused and config == FULL else "")
            records.append(
                {
                    "matrix_arm": config,
                    "item_id": r["item_id"],
                    "condition": r["representation"],
                    "context": text,
                    "context_record": {
                        "logical_ref": name,
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    },
                }
            )
    sets = "corpus/derived/phase5/chunk_set"
    put("chunks.jsonl", "\n".join(chunk_lines) + "\n")
    put(f"{sets}/a.json", json.dumps({"chunk_ids": ids, "chunks": {"logical_ref": "chunks.jsonl"}}))
    put("contexts.json", json.dumps({"records": records}))
    new = [r for r in rows if r["delivery_basis"] == analysis.delivery.NEW]
    mapping = [
        {
            "handle": f"E{n}",
            "item_id": r["item_id"],
            "representation": r["representation"],
            "paper_id": r["paper_id"],
        }
        for n, r in enumerate(new)
    ]
    table("key_unmasked_DO_NOT_UPLOAD/set_3_mapping.csv", mapping)
    put(
        "ingest/set_3/preserved/approved/review_batch_01_approved.json",
        json.dumps(
            [
                {"handle": m["handle"], "status": r["delivery_status"]}
                for m, r in zip(mapping, new, strict=True)
            ]
        ),
    )
    table(
        "published.csv",
        [
            {
                "item_id": r["item_id"],
                "condition": r["representation"],
                "matrix_arm": analysis.BASE,
                "repeat_index": "1",
                "stage_b_status": r["confirmatory_delivery_status"],
            }
            for r in rows
        ],
    )
    for name, arm, field in (
        ("deferred_correctness.csv", FULL, "correctness"),
        ("confirmatory_correctness_as_published.csv", analysis.BASE, "confirmatory_correctness"),
    ):
        table(
            f"correctness/{name}",
            [
                {
                    "arm": arm,
                    "item_id": r["item_id"],
                    "representation": r["representation"],
                    "repeat": "1",
                    "paper_id": r["paper_id"],
                    "correctness": r[field],
                }
                for r in rows
            ],
        )
    kept = [r for r in rows if r["item_id"] != analysis.EXCLUDED]
    put(
        "analysis/set_3/results/statistics.json",
        json.dumps(
            {
                "configuration": FULL,
                "primary": analysis.core(rows, FULL),
                "excluding_source_inconsistent_item": analysis.core(kept, FULL),
            }
        ),
    )
    (root / "analysis/set_3/validation").mkdir()
    return [
        "--out",
        str(root),
        "--set",
        "3",
        "--published",
        str(root / "published.csv"),
        "--correctness",
        str(root / "correctness"),
        "--contexts",
        str(root / "contexts.json"),
        "--context-root",
        str(root),
    ]


@pytest.mark.parametrize("spoiled", [False, True])
def test_full_corpus_recomputation_from_files(tmp_path, monkeypatch, spoiled):
    rows = full_corpus_observations(seed=5)
    reused = sum(r["delivery_basis"] in analysis.delivery.REUSED for r in rows)
    monkeypatch.setattr(verify, "REUSED_COUNT", reused)
    arguments = fixture_files(tmp_path, rows, spoil_reused_context=spoiled)
    if spoiled:
        with pytest.raises(SystemExit):
            verify.main(arguments)
    else:
        verify.main(arguments)
    result = json.loads(
        (tmp_path / "analysis/set_3/validation/independent_recomputation.json").read_bytes()
    )
    assert result["all_pass"] is not spoiled
    assert all(x.startswith("reused context identical") for x in result["failed"])
