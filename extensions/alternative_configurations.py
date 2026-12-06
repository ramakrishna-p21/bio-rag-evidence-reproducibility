"""Consolidated source tables of the confirmatory configuration and the three alternative retrieval
configurations, for evidence delivery and answer correctness.

    python extensions/alternative_configurations.py --out DIR

Reads only the frozen per-configuration delivery statistics (analysis/set_N/results/statistics.json)
and the finalized correctness statistics, and re-lays them out side by side. No estimate is
computed, no contrast between configurations is formed and nothing is pooled. Every table is read
back and compared with its source value by value. Outputs are write-once under DIR/analysis/consolidated.
"""

import argparse
import json
from pathlib import Path

import alternative_delivery as delivery
import reformulation_study
from review_packets import csv_text

from biorag_repro.core.hashing import sha256_file

CONFIGURATIONS = tuple(delivery.WORKLOAD)  # chunk, dense, full corpus: sets 1 to 3
NAMES = {
    "confirmatory": "Confirmatory (BM25, 384 tokens, designated paper)",
    "chunk_robustness": "192-token chunk limit",
    "dense_robustness": "Dense BGE retrieval",
    "scope_robustness": "Full-corpus BM25",
}
ANALYSES = {
    "primary": "resolved|all_items",
    "excluding_source_inconsistent_item": "resolved|excluding_source_inconsistent_item",
}
ESTIMATE = (
    "planned",
    "complete",
    "publications",
    "estimate",
    "ci_low",
    "ci_high",
    "publication_weighted",
    "pw_ci_low",
    "pw_ci_high",
    "bound_low",
    "bound_high",
)
FINAL = delivery.CORRECTNESS / "statistics/statistics.json"


def line(outcome, quantity, configuration, representation, population, r, **extra) -> dict:
    return {
        "outcome": outcome,
        "quantity": quantity,
        "configuration": configuration,
        "representation": representation,
        "population": population,
        **extra,
        **{k: r.get(k) for k in ESTIMATE},
        **{k: r[k] for k in ("unconstrained_bound_low", "unconstrained_bound_high") if k in r},
    }


def pick(rows, **want):
    (hit,) = [r for r in rows if all(r.get(k) == v for k, v in want.items())]
    return hit


def build(delivered: dict, final: dict, analysis: str) -> dict[str, list[dict]]:
    """delivered: configuration -> its delivery statistics block of this analysis (primary or
    excluding the source-inconsistent item); final: the finalized correctness statistics block."""
    reps = reformulation_study.REPRESENTATIONS
    tables: dict[str, list] = {
        k: [] for k in ("rates", "paired", "correspondence", "full_corpus", "unresolved")
    }
    for arm in ("confirmatory", *CONFIGURATIONS):
        for rep in reps:
            source = delivered[arm if arm != "confirmatory" else CONFIGURATIONS[0]]["rates"]
            r = pick(source, configuration=arm, representation=rep)
            tables["rates"].append(
                line(
                    "delivery",
                    "rate",
                    arm,
                    rep,
                    "evaluable",
                    r,
                    positive=r["delivered"],
                    negative=r["not_delivered"],
                    unresolved=r["unresolved"],
                )
            )
            c = pick(final["rates"], arm=arm, representation=rep)
            tables["rates"].append(
                line(
                    "correctness",
                    "rate",
                    arm,
                    rep,
                    "evaluable",
                    c,
                    positive=c["correct"],
                    negative=c["incorrect"],
                    unresolved=c["unresolved"],
                )
            )
            tables["unresolved"].append(
                {
                    "configuration": arm,
                    "representation": rep,
                    "planned": r["planned"],
                    "delivery_unresolved": r["unresolved"],
                    "correctness_unresolved": c["unresolved"],
                }
            )
    for arm in ("confirmatory", *CONFIGURATIONS):
        source = delivered[arm if arm != "confirmatory" else CONFIGURATIONS[0]]
        r = pick(source["representation_difference"], configuration=arm, population="own_pairs")
        tables["paired"].append(
            line("delivery", "representation_difference_JATS_minus_PDF", arm, "", "own_pairs", r)
        )
        c = pick(final["representation_contrasts"], arm=arm)
        tables["paired"].append(
            line("correctness", "representation_difference_JATS_minus_PDF", arm, "", "own_pairs", c)
        )
    for arm in CONFIGURATIONS:
        # both configurations on the questions with all four labels known in this comparison
        for config in ("confirmatory", arm):
            r = pick(
                delivered[arm]["representation_difference"],
                configuration=config,
                population="four_cell_set",
            )
            tables["paired"].append(
                line(
                    "delivery",
                    "representation_difference_JATS_minus_PDF",
                    config,
                    "",
                    "four_cell_set",
                    r,
                    common_with=arm,
                )
            )
        for rep in reps:
            r = pick(delivered[arm]["within_change"], representation=rep)
            tables["paired"].append(
                line("delivery", "within_change_vs_confirmatory", arm, rep, "both_labels_known", r)
            )
            c = pick(
                final["matched_against_confirmatory"],
                comparison=f"{arm} minus confirmatory",
                representation=rep,
            )
            tables["paired"].append(
                line(
                    "correctness", "within_change_vs_confirmatory", arm, rep, "both_labels_known", c
                )
            )
        tables["paired"].append(
            line(
                "delivery",
                "change_in_representation_difference",
                arm,
                "",
                "four_cell_set",
                delivered[arm]["change_in_representation_difference"],
            )
        )
        tables["paired"].append(
            line(
                "correctness",
                "change_in_representation_difference",
                arm,
                "",
                "four_cell_set",
                pick(final["change_in_representation_contrast"], arm=arm),
            )
        )
        for t in delivered[arm]["transition_correctness_summary"]:
            tables["correspondence"].append({"configuration": arm, **t})
    full = delivered["scope_robustness"]
    for t in full["wrong_paper"]:
        tables["full_corpus"].append({"quantity": "wrong_paper_among_not_delivered", **t})
    for t in full["designated_chunk_share"]:
        tables["full_corpus"].append({"quantity": f"designated_chunk_share_{t['unit']}", **t})
    return tables


def read_back(tables: dict, delivered: dict, final: dict, analysis: str) -> int:
    """Every estimate cell of every consolidated row equals the value found again in its source."""
    compared = 0
    for r in tables["paired"] + tables["rates"]:
        arm, rep = r["configuration"], r["representation"]
        src = delivered[arm if arm in delivered else CONFIGURATIONS[0]]
        if r["outcome"] == "delivery":
            if r["quantity"] == "rate":
                s = pick(src["rates"], configuration=arm, representation=rep)
            elif r["quantity"].startswith("representation"):
                if r["population"] == "four_cell_set":
                    src = delivered[r["common_with"]]
                s = pick(
                    src["representation_difference"], configuration=arm, population=r["population"]
                )
            elif r["quantity"].startswith("within"):
                s = pick(src["within_change"], representation=rep)
            else:
                s = src["change_in_representation_difference"]
        elif r["quantity"] == "rate":
            s = pick(final["rates"], arm=arm, representation=rep)
        elif r["quantity"].startswith("representation"):
            s = pick(final["representation_contrasts"], arm=arm)
        elif r["quantity"].startswith("within"):
            s = pick(
                final["matched_against_confirmatory"],
                comparison=f"{arm} minus confirmatory",
                representation=rep,
            )
        else:
            s = pick(final["change_in_representation_contrast"], arm=arm)
        for k in ESTIMATE:
            if r[k] != s.get(k):
                raise SystemExit(f"{analysis} {r['outcome']} {r['quantity']} {arm} {rep}: {k}")
            compared += 1
    return compared


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=delivery.OUT)
    args = parser.parse_args(argv)
    sets = {
        a: json.loads((args.out / f"analysis/set_{n}/results/statistics.json").read_bytes())
        for n, a in enumerate(CONFIGURATIONS, 1)
    }
    final = json.loads(FINAL.read_bytes())
    # the confirmatory rows are the published ones, identical in every configuration's analysis
    for key in ("primary", "excluding_source_inconsistent_item"):
        base = [
            r for r in sets[CONFIGURATIONS[0]][key]["rates"] if r["configuration"] == "confirmatory"
        ]
        for a in CONFIGURATIONS[1:]:
            again = [r for r in sets[a][key]["rates"] if r["configuration"] == "confirmatory"]
            if again != base:
                raise SystemExit(f"confirmatory rows differ in {a}")
    folder = args.out / "analysis/consolidated"
    compared, merged = 0, {}
    for analysis, block in ANALYSES.items():
        delivered = {a: sets[a][analysis] for a in CONFIGURATIONS}
        tables = build(delivered, final[block], analysis)
        compared += read_back(tables, delivered, final[block], analysis)
        for name, rows in tables.items():
            merged.setdefault(name, []).extend({"analysis": analysis, **r} for r in rows)
    for name, rows in merged.items():
        columns = list(dict.fromkeys(k for r in rows for k in r))
        reformulation_study.write_new(
            folder / f"tables/{name}.csv",
            csv_text([{c: r.get(c, "") for c in columns} for r in rows]),
        )
    sources = {
        f"analysis/set_{n}/results/statistics.json": sha256_file(
            args.out / f"analysis/set_{n}/results/statistics.json"
        )
        for n in (1, 2, 3)
    }
    sources["finalized correctness statistics"] = sha256_file(FINAL)
    reformulation_study.write_new(
        folder / "validation/source_receipt.json",
        reformulation_study.dump(
            {
                "all_pass": True,
                "values_compared_with_sources": compared,
                "sources_sha256": sources,
                "note": "re-laid out only; no estimate computed, no cross-configuration contrast formed",
                "tables": {k: len(v) for k, v in merged.items()},
            }
        ),
    )
    print(
        f"{compared} values compared; tables {', '.join(f'{k}={len(v)}' for k, v in merged.items())}"
    )


if __name__ == "__main__":
    main()
