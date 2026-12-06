"""Independent recomputation of the splitting-intervention correctness analysis.

Standard library only; nothing from splitting_correctness, splitting_delivery or the project package.
Original labels come from the published analysis table, intervention labels from the scored
observations plus the approved decision file, delivery from the closed delivery integration.
Bounds and bootstrap reuse the standalone recomputation of the delivery study. The main outputs
are read only to be compared.

    python3 extensions/splitting_correctness_verify.py --experiment DIR
"""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from splitting_delivery_verify import FINAL, OUT, REPS, Checks, L, load, measure, table

TABLE = FINAL / (
    "stage_a_published_seed20261124/analysis/analysis_table/"
    "drv_9b50643706ddbab70c4fe5c274a1ef83c5a95784d44d2730ef2365abe6945ff1.csv"
)
DEFERRED = OUT.parent / f"{L.DEFERRED}/closure_stage_c/final/integrated_decisions.csv"
EXCLUDED = "q_fc2db90385b5416c827a24bb9313f8d2"
STATES = ("correct", "incorrect", "non_evaluable", "missing")
WHENS = ("original", "intervention")
KINDS = (
    "recovered",
    "newly_incorrect",
    "unchanged_correct",
    "unchanged_incorrect",
    "unresolved_transition",
    "missing_transition",
)
DELIVERY_KINDS = (
    "delivered_both",
    "not_delivered_both",
    "recovered",
    "new_failure",
    "unresolved_transition",
)
AS_LABEL = {"correct": "delivered", "incorrect": "not_delivered", "non_evaluable": "unresolved"}


def digest(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def kind(before, after) -> str:
    if "missing" in (before, after):
        return "missing_transition"
    if "non_evaluable" in (before, after):
        return "unresolved_transition"
    return {
        ("incorrect", "correct"): "recovered",
        ("correct", "incorrect"): "newly_incorrect",
        ("correct", "correct"): "unchanged_correct",
        ("incorrect", "incorrect"): "unchanged_incorrect",
    }[before, after]


def delivery_kind(before, after) -> str:
    if "unresolved" in (before, after):
        return "unresolved_transition"
    return {
        ("delivered", "delivered"): "delivered_both",
        ("not_delivered", "not_delivered"): "not_delivered_both",
        ("not_delivered", "delivered"): "recovered",
        ("delivered", "not_delivered"): "new_failure",
    }[before, after]


def integrate(experiment: Path, checks: Checks) -> dict:
    """(item, representation) -> labels, rebuilt from the retained inputs."""
    scored = experiment / "scored"
    key = scored / "key_unmasked_DO_NOT_UPLOAD"
    decisions_path = experiment / "final/decisions/decisions_final.csv"
    checks(
        "approved decision file identity",
        digest(decisions_path)
        == "00b4d726a8f12c09679824645712a13c843162e598c3f9dd25158fc17f0358a4",
    )
    decisions = table(decisions_path)
    template = table(scored / "review/batch_01/decisions_template.csv")
    review_key = table(key / "review_key.csv")
    pairs = [(r["packet_id"], r["group"]) for r in decisions]
    checks(
        "13 decisions correspond to template and review key, in order",
        len(pairs) == 13
        and pairs
        == [(r["packet_id"], r["group"]) for r in template]
        == [(r["packet_id"], r["group"]) for r in review_key],
    )
    checks(
        "permitted statuses, complete rationales",
        all(r["status"] in STATES[:3] and r["rationale"].strip() for r in decisions),
    )
    checks(
        "decision-group counts 10/2/1",
        Counter(r["status"] for r in decisions)
        == {"correct": 10, "incorrect": 2, "non_evaluable": 1},
    )
    by_group = {r["group"]: r for r in decisions}
    observations = table(key / "observations.csv")
    expected_members = {r["group"]: set(r["observation_keys"].split()) for r in review_key}
    members = defaultdict(set)
    deferred = defaultdict(set)
    for r in table(DEFERRED):
        deferred[r["decision_key"]].add(r["effective_status"])
    published = {
        (r["item_id"], r["condition"]): r
        for r in table(TABLE)
        if r["matrix_arm"] == "confirmatory" and r["repeat_index"] == "1"
    }
    delivery = {
        (r["item_id"], r["representation"]): r
        for r in table(OUT / "closure/integrated/intervention_stage_b_integrated_610.csv")
    }
    integrated = {
        r["observation_key"]: r
        for r in table(experiment / "final/analysis/integrated_observations.csv")
    }
    data = {}
    for r in observations:
        status, basis = r["status"], r["basis"]
        if basis == "new_review":
            members[r["group"]].add(r["observation_key"])
            status, basis = by_group[r["group"]]["status"], "researcher_decision"
            checks.quiet(
                f"rationale preserved {r['observation_key']}",
                integrated[r["observation_key"]]["decision_rationale"]
                == by_group[r["group"]]["rationale"],
            )
        elif basis == "reused_judgment":
            past = [h.split("=") for h in r["history"].split("; ")]
            checks.quiet(
                f"reused history agrees {r['observation_key']}",
                {s.split(" ")[0] for _, s in past} == {status}
                and any("other wordings only" not in s for _, s in past),
            )
            if any(source.startswith("deferred") for source, _ in past):
                checks.quiet(
                    f"deferred record {r['observation_key']}", deferred[r["group"]] == {status}
                )
        else:
            checks.quiet(
                f"deterministic row {r['observation_key']}",
                basis == "deterministic" and not r["group"],
            )
        mine = integrated[r["observation_key"]]
        checks.quiet(
            f"integrated row {r['observation_key']}",
            (mine["status"], mine["basis"]) == (status, basis),
        )
        k = (r["item_id"], r["representation"])
        o, d = published[k], delivery[k]
        checks.quiet(
            f"join {k}",
            o["observation_key"] == r["original_observation_key"]
            and o["paper_id"] == r["paper_id"] == d["paper_id"],
        )
        if r["input_set"] == "controls":
            checks.quiet(f"control status unchanged {k}", status == o["stage_c_status"])
        data[k] = {
            "paper": r["paper_id"],
            "changed": r["input_set"] == "changed",
            "basis": basis,
            "original": o["stage_c_status"],
            "intervention": status,
            # an identical response is one unknown at both times
            "shared": mine["shared"] == "True",
            "original_delivery": d["baseline_status"],
            "intervention_delivery": d["intervention_status"],
        }
    checks("review membership equals the review key", dict(members) == expected_members)
    checks(
        "610 observations, 305 per representation, 39 publications",
        len(observations) == len(integrated) == len(data) == 610
        and Counter(k[1] for k in data) == {"JATS": 305, "PDF_DOCLING": 305}
        and len({v["paper"] for v in data.values()}) == 39,
    )
    checks("no row-level discrepancy", not checks.failed)
    return data


def slot(data, k, when, coefficient):
    v = data[k]
    return coefficient, AS_LABEL[v[when]], f"{k}{'shared' if v['shared'] else when}"


def estimate(data, keys, terms) -> dict:
    """terms: [(representation or None, when, coefficient)] per unit in keys."""
    units = [
        (data[k[0]]["paper"], [slot(data, key, when, c) for key, (when, c) in zip(k, terms)])
        for k in keys
    ]
    return measure(units)


def recompute(data, published, checks, label):
    items = sorted({i for i, _ in data})
    checks(
        f"{label}: nothing missing",
        not any("missing" in (v["original"], v["intervention"]) for v in data.values()),
    )
    for rep in REPS:
        mine = [(i, rep) for i in items]
        paired = [
            k for k in mine if "non_evaluable" not in (data[k]["original"], data[k]["intervention"])
        ]
        for population, group in (("marginal", mine), ("paired_complete", paired)):
            for when in WHENS:
                e = estimate(data, [(k,) for k in group], [(when, 1)])
                e |= {s: sum(data[k][when] == s for k in group) for s in STATES}
                (theirs,) = [
                    r
                    for r in published["rates"]
                    if (r["representation"], r["population"], r["condition"])
                    == (rep, population, when)
                ]
                checks.same(f"{label}: rate {rep} {population} {when}", e, theirs)
        e = estimate(data, [(k, k) for k in mine], [("original", -1), ("intervention", 1)])
        (theirs,) = [r for r in published["within"] if r["representation"] == rep]
        checks.same(f"{label}: within {rep}", e, theirs)
        for subset, group in (
            ("all", mine),
            ("input_changed", [k for k in mine if data[k]["changed"]]),
            ("input_identical", [k for k in mine if not data[k]["changed"]]),
        ):
            count = Counter(kind(data[k]["original"], data[k]["intervention"]) for k in group)
            cells = Counter((data[k]["original"], data[k]["intervention"]) for k in group)
            e = {
                "n": len(group),
                **{x: count[x] for x in KINDS},
                **{f"{a}_to_{b}": cells[a, b] for a in STATES for b in STATES},
            }
            (theirs,) = [
                r
                for r in published["transitions"]
                if (r["representation"], r["subset"]) == (rep, subset)
            ]
            checks.same(f"{label}: transitions {rep} {subset}", e, theirs)
        cross = Counter(
            (
                delivery_kind(data[k]["original_delivery"], data[k]["intervention_delivery"]),
                kind(data[k]["original"], data[k]["intervention"]),
            )
            for k in mine
        )
        for d in DELIVERY_KINDS:
            (theirs,) = [
                r
                for r in published["delivery_by_correctness"]
                if (r["representation"], r["delivery_transition"]) == (rep, d)
            ]
            checks.same(
                f"{label}: delivery x correctness {rep} {d}",
                {x: cross[d, x] for x in KINDS},
                theirs,
            )
        for when in WHENS:
            for d in ("delivered", "not_delivered", "unresolved"):
                count = Counter(data[k][when] for k in mine if data[k][f"{when}_delivery"] == d)
                (theirs,) = [
                    r
                    for r in published["correctness_by_delivery"]
                    if (r["representation"], r["condition"], r["delivery"]) == (rep, when, d)
                ]
                checks.same(
                    f"{label}: correctness by delivery {rep} {when} {d}",
                    {s: count[s] for s in STATES},
                    theirs,
                )

    four = [i for i in items if all(data[i, r][w] != "non_evaluable" for r in REPS for w in WHENS)]
    results = {}
    for when in WHENS:
        for population, group in (("own_pairs", items), ("four_cell_set", four)):
            e = estimate(
                data, [((i, "JATS"), (i, "PDF_DOCLING")) for i in group], [(when, 1), (when, -1)]
            )
            name = f"JATS minus PDF_DOCLING, {when}"
            (theirs,) = [
                r
                for r in published["contrast"]
                if (r["estimand"], r["population"]) == (name, population)
            ]
            checks.same(f"{label}: contrast {when} {population}", e, theirs)
            results[when, population] = e
    keys = [tuple((i, rep) for _ in WHENS for rep in REPS) for i in items]
    e = estimate(
        data, keys, [("original", -1), ("original", 1), ("intervention", 1), ("intervention", -1)]
    )
    checks.same(f"{label}: contrast change", e, published["contrast"][-1])
    checks(
        f"{label}: change equals after minus before on the four-cell set",
        e["complete"] == len(four)
        and abs(
            e["estimate"]
            - results["intervention", "four_cell_set"]["estimate"]
            + results["original", "four_cell_set"]["estimate"]
        )
        < 1e-12,
    )


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=Path, default=OUT.parent / "splitting_answers")
    args = parser.parse_args(argv)
    checks = Checks()
    data = integrate(args.experiment, checks)
    statistics = args.experiment / "final/analysis/statistics.json"
    published = load(statistics)
    kept = {k: v for k, v in data.items() if k[0] != EXCLUDED}
    checks("exclusion removes two observations", len(data) - len(kept) == 2)
    recompute(data, published["primary"], checks, "primary")
    recompute(kept, published["excluding_source_inconsistent_item"], checks, "sensitivity")
    counts = {
        "status": dict(Counter(v["intervention"] for v in data.values())),
        "basis_by_status": {
            f"{b}/{s}": n
            for (b, s), n in sorted(
                Counter((v["basis"], v["intervention"]) for v in data.values()).items()
            )
        },
        "changed_transitions_by_intervention_basis": {
            f"{r}/{t}/{b}": n
            for (r, t, b), n in sorted(
                Counter(
                    (k[1], kind(v["original"], v["intervention"]), v["basis"])
                    for k, v in data.items()
                    if v["original"] != v["intervention"]
                ).items()
            )
        },
    }
    report = {
        "all_pass": not checks.failed,
        "checks": len(checks.log),
        "values_compared": checks.compared,
        "failed": checks.failed,
        **counts,
        "statistics_sha256": digest(statistics),
        "log": checks.log,
    }
    path = args.experiment / "final/validation/independent_verification.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x") as handle:
        json.dump(report, handle, indent=1)
    print(json.dumps({k: v for k, v in report.items() if k != "log"}, indent=1))
    if checks.failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
