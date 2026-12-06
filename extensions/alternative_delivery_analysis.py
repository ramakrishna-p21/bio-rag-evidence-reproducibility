"""Exploratory evidence delivery of one alternative retrieval configuration against the
confirmatory one: the approved common analysis specification, on the frozen integrated table.

    python extensions/alternative_delivery_analysis.py --arm chunk_robustness

Estimation and missingness are those of the intervention delivery analysis. No judgment is made or
changed. Outputs are write-once under --out/analysis.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import alternative_delivery as delivery
import deferred_correctness as dc
import reformulation_study
import splitting_delivery
import splitting_intervention
from review_packets import csv_text

from biorag_repro.core.hashing import sha256_file

SCOPE = "exploratory and retrospective: evidence delivery of an alternative retrieval configuration"
BASE = "confirmatory"
REPS = reformulation_study.REPRESENTATIONS
J, P = REPS
STATUSES = delivery.STATUSES
CORRECTNESS = ("correct", "incorrect", "non_evaluable")
KINDS = splitting_delivery.KINDS
CORRECTNESS_KINDS = ("correct_both", "incorrect_both", "gained", "lost", "unknown_transition")
EXCLUDED = dc.SOURCE_ITEM


# ---- pure helpers (tested) -------------------------------------------------------------------


def status_of(row: dict, config: str) -> str:
    return row["confirmatory_delivery_status" if config == BASE else "delivery_status"]


def correctness_of(row: dict, config: str) -> str:
    return row["confirmatory_correctness" if config == BASE else "correctness"]


def delivery_label(row: dict, config: str):
    """Every unresolved label of a new judgment is its own unknown. A reused historical label is
    the confirmatory one carried through identical content: one unknown on both sides."""
    shared = row.get("delivery_basis") in delivery.REUSED
    name = f"{row['item_id']}/{row['representation']}/{'reused' if shared else config}"
    return splitting_delivery.encode(status_of(row, config), name)


def correctness_label(row: dict, config: str):
    name = f"{row['item_id']}/{row['representation']}/{config}"
    return {"correct": 1, "incorrect": 0, "non_evaluable": name}[correctness_of(row, config)]


def correctness_kind(before: str, after: str) -> str:
    if "non_evaluable" in (before, after):
        return "unknown_transition"
    return {
        ("correct", "correct"): "correct_both",
        ("incorrect", "incorrect"): "incorrect_both",
        ("incorrect", "correct"): "gained",
        ("correct", "incorrect"): "lost",
    }[before, after]


def counted(values, names) -> dict:
    c = Counter(values)
    return {n: c[n] for n in names}


def by_question(rows: list) -> list[tuple]:
    """(publication, JATS row, PDF row) per question, in question order."""
    return splitting_delivery.pairs(rows)


def wrong_paper(rows: list) -> list[dict]:
    """Among not_delivered: no included chunk from the item's publication (wrong paper) against at
    least one (within paper). An unresolved label may or may not belong to the denominator."""
    out = []
    for rep in REPS:
        mine = [r for r in rows if r["representation"] == rep]
        missed = [r for r in mine if r["delivery_status"] == "not_delivered"]
        wrong = sum(not int(r["designated_paper_chunks"]) for r in missed)
        open_rows = [r for r in mine if r["delivery_status"] == "unresolved"]
        u_wrong = sum(not int(r["designated_paper_chunks"]) for r in open_rows)
        u_within = len(open_rows) - u_wrong
        value = {
            "representation": rep,
            "observations": len(mine),
            "not_delivered": len(missed),
            "wrong_paper": wrong,
            "within_paper": len(missed) - wrong,
            "unresolved": len(open_rows),
            "unresolved_without_designated_chunk": u_wrong,
        }
        e = (
            splitting_delivery.estimate(
                [(r["paper_id"], [int(not int(r["designated_paper_chunks"]))]) for r in missed], [1]
            )
            if missed
            else {}
        )
        value |= {
            k: e.get(k)
            for k in (
                "estimate",
                "publication_weighted",
                "ci_low",
                "ci_high",
                "pw_ci_low",
                "pw_ci_high",
                "publications",
            )
        }
        low, high = len(missed) + u_within, len(missed) + u_wrong
        value["bound_low"] = wrong / low if low else None
        value["bound_high"] = (wrong + u_wrong) / high if high else None
        out.append(value)
    return out


def chunk_share(rows: list) -> list[dict]:
    """Share of included chunks from the item's publication: mean of the per-context share (the
    common item-weighted rule) and, beside it, the share of all included chunks."""
    out = []
    for rep in REPS:
        mine = [r for r in rows if r["representation"] == rep]
        held = [
            (r["paper_id"], int(r["included_chunks"]), int(r["designated_paper_chunks"]))
            for r in mine
            if int(r["included_chunks"])
        ]
        units = {
            "context": [(p, [d / n]) for p, n, d in held],
            "chunk": [(p, [int(i < d)]) for p, n, d in held for i in range(n)],
        }
        for unit, data in units.items():
            e = splitting_delivery.estimate(data, [1])
            out.append(
                {
                    "representation": rep,
                    "unit": unit,
                    "observations": len(mine),
                    "empty_contexts": len(mine) - len(held),
                    "included_chunks": sum(n for _, n, _ in held),
                    "designated_paper_chunks": sum(d for _, _, d in held),
                    **{
                        k: e[k]
                        for k in (
                            "planned",
                            "publications",
                            "estimate",
                            "publication_weighted",
                            "ci_low",
                            "ci_high",
                            "pw_ci_low",
                            "pw_ci_high",
                        )
                    },
                }
            )
    return out


def core(rows: list, arm: str) -> dict:
    """Estimands 1-6 on one population; for the full corpus also estimand 7."""
    configs = (BASE, arm)
    out: dict = {
        "questions": len({r["item_id"] for r in rows}),
        "observations": len(rows),
        "publications": len({r["paper_id"] for r in rows}),
        "rates": [],
        "representation_difference": [],
        "representation_pair_counts": [],
        "within_change": [],
        "transitions": [],
        "delivery_by_correctness": [],
        "correctness_by_delivery": [],
        "discordance": [],
        "joint_transitions": [],
        "transition_correctness_summary": [],
    }
    questions = by_question(rows)
    for config in configs:
        for rep in REPS:
            mine = [r for r in rows if r["representation"] == rep]
            counts = counted((status_of(r, config) for r in mine), STATUSES)
            e = splitting_delivery.estimate(
                [(r["paper_id"], [delivery_label(r, config)]) for r in mine], [1]
            )
            out["rates"].append({"configuration": config, "representation": rep, **counts, **e})

            cross = Counter((status_of(r, config), correctness_of(r, config)) for r in mine)
            out["delivery_by_correctness"] += [
                {
                    "configuration": config,
                    "representation": rep,
                    "delivery": d,
                    "correctness": c,
                    "observations": cross[d, c],
                }
                for d in STATUSES
                for c in CORRECTNESS
            ]
            for status in STATUSES:
                group = [r for r in mine if status_of(r, config) == status]
                if group:
                    e = splitting_delivery.estimate(
                        [(r["paper_id"], [correctness_label(r, config)]) for r in group], [1]
                    )
                    out["correctness_by_delivery"].append(
                        {
                            "configuration": config,
                            "representation": rep,
                            "delivery": status,
                            **counted((correctness_of(r, config) for r in group), CORRECTNESS),
                            **e,
                        }
                    )
            out["discordance"].append(
                {
                    "configuration": config,
                    "representation": rep,
                    "observations": len(mine),
                    "correct_without_delivered_evidence": cross["not_delivered", "correct"],
                    "correct_with_unresolved_delivery": cross["unresolved", "correct"],
                    "incorrect_with_delivered_evidence": cross["delivered", "incorrect"],
                }
            )

        data = [
            (paper, [delivery_label(a, config), delivery_label(b, config)])
            for paper, a, b in questions
        ]
        missing = {
            f"unresolved_{rep}": sum(status_of(q[n], config) == "unresolved" for q in questions)
            for n, rep in enumerate(REPS, 1)
        }
        out["representation_difference"].append(
            {
                "configuration": config,
                "population": "own_pairs",
                **splitting_delivery.estimate(data, [1, -1]),
                **missing,
            }
        )
        pairs = Counter((status_of(a, config), status_of(b, config)) for _, a, b in questions)
        out["representation_pair_counts"] += [
            {"configuration": config, J: x, P: y, "questions": pairs[x, y]}
            for x in STATUSES
            for y in STATUSES
        ]

    four = [
        q for q in questions if all(status_of(r, c) != "unresolved" for r in q[1:] for c in configs)
    ]
    for config in configs:
        data = [
            (paper, [delivery_label(a, config), delivery_label(b, config)]) for paper, a, b in four
        ]
        out["representation_difference"].append(
            {
                "configuration": config,
                "population": "four_cell_set",
                **splitting_delivery.estimate(data, [1, -1]),
                **{f"unresolved_{rep}": 0 for rep in REPS},
            }
        )
    data = [
        (paper, [delivery_label(r, c) for c in (arm, BASE) for r in (a, b)])
        for paper, a, b in questions
    ]
    out["change_in_representation_difference"] = {
        **splitting_delivery.estimate(data, [1, -1, -1, 1]),
        **{
            f"unresolved_{rep}_{c}": sum(status_of(q[n], c) == "unresolved" for q in questions)
            for c in (arm, BASE)
            for n, rep in enumerate(REPS, 1)
        },
    }

    for rep in REPS:
        mine = [r for r in rows if r["representation"] == rep]
        data = [(r["paper_id"], [delivery_label(r, BASE), delivery_label(r, arm)]) for r in mine]
        out["within_change"].append(
            {
                "representation": rep,
                **splitting_delivery.estimate(data, [-1, 1]),
                **{
                    f"unresolved_{c}": sum(status_of(r, c) == "unresolved" for r in mine)
                    for c in configs
                },
            }
        )
        kinds = [splitting_delivery.transition(status_of(r, BASE), status_of(r, arm)) for r in mine]
        table = Counter((status_of(r, BASE), status_of(r, arm)) for r in mine)
        out["transitions"].append(
            {
                "representation": rep,
                "n": len(mine),
                **counted(kinds, KINDS),
                "table": {a: {b: table[a, b] for b in STATUSES} for a in STATUSES},
            }
        )
        joint = Counter(
            (status_of(r, BASE), status_of(r, arm), correctness_of(r, BASE), correctness_of(r, arm))
            for r in mine
        )
        out["joint_transitions"] += [
            {
                "representation": rep,
                "delivery_confirmatory": a,
                "delivery_configuration": b,
                "correctness_confirmatory": c,
                "correctness_configuration": d,
                "questions": joint[a, b, c, d],
            }
            for a in STATUSES
            for b in STATUSES
            for c in CORRECTNESS
            for d in CORRECTNESS
        ]
        for kind in KINDS:
            group = [r for r, k in zip(mine, kinds, strict=True) if k == kind]
            out["transition_correctness_summary"].append(
                {
                    "representation": rep,
                    "delivery_transition": kind,
                    "questions": len(group),
                    **counted(
                        (
                            correctness_kind(correctness_of(r, BASE), correctness_of(r, arm))
                            for r in group
                        ),
                        CORRECTNESS_KINDS,
                    ),
                }
            )
    if arm == delivery.FULL_CORPUS:
        out["wrong_paper"] = wrong_paper(rows)
        out["designated_chunk_share"] = chunk_share(rows)
    return out


# ---- run --------------------------------------------------------------------------------------


def frozen_table(out: Path, number: int, checks) -> tuple[Path, list, dict]:
    folder = out / f"ingest/set_{number}"
    listed = [x.split(maxsplit=1) for x in (folder / "SHA256SUMS").read_text().splitlines()]
    checks.add(
        "frozen judgments unchanged",
        all(sha256_file(folder / n) == d for d, n in listed),
        f"{len(listed)} files",
    )
    approval = json.loads((folder / "approval_record.json").read_bytes())
    path = folder / "integrated/delivery_observations.csv"
    checks.add(
        "integrated table is the frozen one", sha256_file(path) == approval["integrated_sha256"]
    )
    return path, reformulation_study.read_csv(path), approval


def reproduce_published(rows: list, result: dict, arm: str, checks) -> None:
    published = next(
        r
        for r in result["representation_difference"]
        if r["configuration"] == BASE and r["population"] == "own_pairs"
    )
    checks.add(
        "confirmatory delivery difference reproduces the published -11.81 pp on 288 pairs",
        published["complete"] == 288 and round(100 * published["estimate"], 2) == -11.81,
    )
    final = json.loads((delivery.CORRECTNESS / "statistics/statistics.json").read_bytes())
    stored = final["resolved|all_items"]["matched_against_confirmatory"]
    for rep in REPS:
        mine = dc.estimate(
            [
                (
                    r["paper_id"],
                    *[
                        {"correct": 1, "incorrect": 0}.get(correctness_of(r, c))
                        for c in (arm, BASE)
                    ],
                )
                for r in sorted(rows, key=lambda r: r["item_id"])
                if r["representation"] == rep
            ],
            (1, -1),
        )
        (theirs,) = [
            x
            for x in stored
            if x["comparison"] == f"{arm} minus confirmatory" and x["representation"] == rep
        ]
        checks.add(
            f"finalized correctness change reproduced from the frozen table: {rep}",
            all(
                mine[k] == theirs[k]
                for k in ("complete", "estimate", "publication_weighted", "ci_low", "ci_high")
            ),
        )


def consistency(result: dict, arm: str, label: str, checks) -> None:
    n = result["questions"]
    ok = all(
        r["planned"] == n
        and sum(r[s] for s in STATUSES) == n
        and r["complete"] == r["delivered"] + r["not_delivered"]
        for r in result["rates"]
    )
    ok &= all(
        sum(sum(row.values()) for row in t["table"].values()) == n and sum(t[k] for k in KINDS) == n
        for t in result["transitions"]
    )
    for key, field, parts in (
        ("delivery_by_correctness", "observations", 4),
        ("joint_transitions", "questions", 2),
    ):
        ok &= sum(x[field] for x in result[key]) == parts * n
    ok &= all(
        sum(x["questions"] for x in result["representation_pair_counts"] if x["configuration"] == c)
        == n
        for c in (BASE, arm)
    )
    rate = {(r["configuration"], r["representation"]): r for r in result["rates"]}
    four = result["change_in_representation_difference"]
    restricted = {
        r["configuration"]: r
        for r in result["representation_difference"]
        if r["population"] == "four_cell_set"
    }
    ok &= restricted[arm]["complete"] == restricted[BASE]["complete"] == four["complete"]
    ok &= (
        abs(four["estimate"] - (restricted[arm]["estimate"] - restricted[BASE]["estimate"])) < 1e-12
    )
    for w in result["within_change"]:
        t = next(t for t in result["transitions"] if t["representation"] == w["representation"])
        ok &= w["complete"] == n - t["unresolved_transition"]
        ok &= abs(w["estimate"] - (t["recovered"] - t["new_failure"]) / w["complete"]) < 1e-12
    for w in result.get("wrong_paper", []):
        r = rate[arm, w["representation"]]
        ok &= w["wrong_paper"] + w["within_paper"] == w["not_delivered"] == r["not_delivered"]
        ok &= w["unresolved"] == r["unresolved"] and w["observations"] == n
    for r in rate.values():
        ok &= abs(r["estimate"] - r["delivered"] / r["complete"]) < 1e-12
    checks.add(f"counts, denominators and identities agree: {label}", ok)


def labels_have_declared_basis(rows: list, arm: str, checks) -> None:
    """New judgments and, for the full corpus, the eligible historical ones carried unchanged."""
    new = [r for r in rows if r["delivery_basis"] == delivery.NEW]
    old = [r for r in rows if r["delivery_basis"] in delivery.REUSED]
    checks.add(
        "labels: the planned number of new and of eligible historical judgments",
        (len(old), len(new)) == delivery.WORKLOAD[arm] and len(old) + len(new) == len(rows),
    )
    checks.add(
        "every reused label sits on the confirmatory context and equals its published label",
        all(
            r["context_identical_to_confirmatory"] == "True"
            and r["delivery_status"] == r["confirmatory_delivery_status"]
            for r in old
        ),
    )
    # Without reuse a new judgment on a confirmatory context would be a second reading of it.
    if not old:
        checks.add(
            "every new judgment is on a context of its own",
            all(r["context_identical_to_confirmatory"] == "False" for r in new),
        )


def analyse(args) -> None:
    checks = delivery.deferred_correctness_prepare.Checks()
    delivery.authorized(args.out)
    number = list(delivery.WORKLOAD).index(args.arm) + 1
    path, rows, approval = frozen_table(args.out, number, checks)
    published_sha = sha256_file(splitting_intervention.TABLE)
    checks.add(
        "one configuration, 305 questions, both representations, 39 publications",
        {r["configuration"] for r in rows} == {args.arm}
        and len(rows) == 610
        and len({(r["item_id"], r["representation"]) for r in rows}) == 610
        and len({r["paper_id"] for r in rows}) == 39,
    )
    labels_have_declared_basis(rows, args.arm, checks)
    kept = [r for r in rows if r["item_id"] != EXCLUDED]
    checks.add("exclusion removes one question, two observations", len(rows) - len(kept) == 2)
    results = {
        "primary": core(rows, args.arm),
        "excluding_source_inconsistent_item": core(kept, args.arm),
    }
    reproduce_published(rows, results["primary"], args.arm, checks)
    for label, value in results.items():
        consistency(value, args.arm, label, checks)
    totals = {
        s: sum(r[s] for r in results["primary"]["rates"] if r["configuration"] == args.arm)
        for s in STATUSES
    }
    checks.add(
        "configuration counts equal the approved counts",
        totals == approval.get("integrated_counts", approval["counts"]),
    )
    checks.add(
        "published confirmatory table untouched",
        sha256_file(splitting_intervention.TABLE) == published_sha,
    )

    folder = args.out / f"analysis/set_{number}"
    statistics = {
        "scope": SCOPE,
        "configuration": args.arm,
        "settings": {
            "resamples": dc.RESAMPLES,
            "seed": dc.SEED,
            "interval": "whole-publication percentile bootstrap, 95%",
            "bootstrap": "deferred_correctness.boot, publications in sorted order",
            "signs": (
                "within change: configuration minus confirmatory; representation "
                "difference: JATS minus PDF_DOCLING; change in difference: "
                "configuration difference minus confirmatory difference"
            ),
        },
        **(
            {
                "full_corpus": {
                    "shared_unknowns": "a reused unresolved label is one unknown in both configurations",
                    "chunk_share_units": "context: mean per-context share (item-weighted rule); chunk: "
                    "share of all included chunks",
                    "wrong_paper_bounds": "item-weighted bounds on the share among not_delivered",
                }
            }
            if args.arm == delivery.FULL_CORPUS
            else {"not_applicable": {"wrong_paper_separation": "full-corpus configuration only"}}
        ),
        "excluded_item_id": EXCLUDED,
        "integrated_sha256": sha256_file(path),
        "frozen_utc": approval["frozen_utc"],
        "published_table_sha256": published_sha,
        "analysis_plan_sha256": approval["analysis_plan_sha256"],
        **results,
    }
    reformulation_study.write_new(
        folder / "results/statistics.json", reformulation_study.dump(statistics)
    )
    for key in results["primary"]:
        if not isinstance(results["primary"][key], list | dict):
            continue
        flat = []
        for name, value in results.items():
            for r in value[key] if isinstance(value[key], list) else [value[key]]:
                if key == "transitions":
                    r = {
                        **{k: v for k, v in r.items() if k != "table"},
                        **{
                            f"{a}__to__{b}": n
                            for a, row in r["table"].items()
                            for b, n in row.items()
                        },
                    }
                flat.append({"analysis": name, **r})
        columns = list(dict.fromkeys(k for r in flat for k in r))
        reformulation_study.write_new(
            folder / f"tables/{key}.csv",
            csv_text([{c: r.get(c, "") for c in columns} for r in flat]),
        )
    reformulation_study.write_new(
        folder / "validation/analysis_receipt.json",
        reformulation_study.dump({"all_pass": True, "checks": list(checks)}),
    )
    print(
        f"{len(checks)} checks passed; statistics {sha256_file(folder / 'results/statistics.json')}"
    )


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arm", choices=tuple(delivery.WORKLOAD), default="chunk_robustness")
    parser.add_argument("--out", type=Path, default=delivery.OUT)
    analyse(parser.parse_args(argv))


if __name__ == "__main__":
    main()
