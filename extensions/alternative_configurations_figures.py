"""Comparison figures of the confirmatory and the three alternative configurations, drawn only from
the consolidated source tables.

    /usr/bin/python3 extensions/alternative_configurations_figures.py --consolidated DIR

DIR is analysis/consolidated. Writes DIR/figures: vector PDF, 600 dpi PNG, source_data/, captions.md,
validation_log.json and environment.txt. Plotted positions are read back from the drawn artists.
"""

import argparse
import csv
import json
import platform
import shlex
import sys
from pathlib import Path

import matplotlib
import numpy as np
import reformulation_figures as base
from reformulation_figures import COL, MARK, REPS
from splitting_delivery_figures import SETTINGS, bounds, find, interval

plt = base.plt
ORDER = ("confirmatory", "chunk_robustness", "dense_robustness", "scope_robustness")
SHORT = {
    "confirmatory": "Confirmatory",
    "chunk_robustness": "192-token",
    "dense_robustness": "Dense",
    "scope_robustness": "Full corpus",
}
FIELDS = (
    "planned",
    "complete",
    "estimate",
    "ci_low",
    "ci_high",
    "publication_weighted",
    "pw_ci_low",
    "pw_ci_high",
    "bound_low",
    "bound_high",
)
PUBLICATION = ("publication_weighted", "pw_ci_low", "pw_ci_high")
SCOPE = "Exploratory and retrospective; the confirmatory analysis is the only confirmatory one."


def load(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for r in rows:
        for k in FIELDS:
            r[k] = float(r[k]) if r.get(k) not in (None, "") else None
    return rows


def row(figure, panel, label, r) -> dict:
    return {
        "figure": figure,
        "panel": panel,
        "label": label,
        "outcome": r["outcome"],
        "configuration": r["configuration"],
        "representation": r["representation"],
        "population": r["population"],
        **{k: r[k] for k in FIELDS},
    }


def figure_rates(t, ck):
    name = "alternative_configurations_rates"
    rates = [r for r in t["rates"] if r["analysis"] == "primary"]
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.1), sharey=True)
    fig.subplots_adjust(left=0.22, right=0.98, top=0.88, bottom=0.2, wspace=0.12)
    out, ys = [], {}
    for ax, outcome, letter in zip(axes, ("delivery", "correctness"), "AB"):
        y, ticks = 0.0, []
        for rep in REPS:
            for arm in ORDER:
                r = find(rates, outcome=outcome, configuration=arm, representation=rep)
                interval(ax, ck, name, r, y, COL[rep], MARK[rep], filled=arm != "confirmatory")
                bounds(ax, ck, name, r, y - 0.2)
                ticks.append((y, f"{rep}\n{SHORT[arm]}" if arm == "confirmatory" else SHORT[arm]))
                out.append(row(name, letter, f"{rep} {arm}", r))
                y -= 0.55
            y -= 0.5
        ax.set_xlim(0, 100.5)
        ax.set_xlabel(
            "Evidence delivered, % of evaluable"
            if outcome == "delivery"
            else "Answer correct, % of evaluable"
        )
        base.style(ax)
        base.tag(fig, ax, letter)
        ys[outcome] = ticks
    axes[0].set_yticks([t[0] for t in ys["delivery"]], [t[1] for t in ys["delivery"]], fontsize=7)
    caption = (
        f"**{name}.** {SCOPE} Marginal rate per representation and configuration among evaluable "
        "observations (305 questions planned per cell; confirmatory open symbols, alternatives filled). "
        "**A**, evidence delivered; **B**, answer correct (finalized scientific labels). Dots are "
        "item-weighted with their interval; the gold bar is the missingness bound over all 305. Rates "
        "are marginal and are not paired differences. "
        f"{SETTINGS}"
    )
    return fig, name, out, caption


def figure_change(t, ck):
    name = "alternative_configurations_within_change"
    rows_ = [
        r
        for r in t["paired"]
        if r["analysis"] == "primary" and r["quantity"] == "within_change_vs_confirmatory"
    ]
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.9), sharey=True)
    fig.subplots_adjust(left=0.22, right=0.98, top=0.88, bottom=0.2, wspace=0.12)
    out, ticks = [], []
    for ax, outcome, letter in zip(axes, ("delivery", "correctness"), "AB"):
        y, ticks = 0.0, []
        for rep in REPS:
            for arm in ORDER[1:]:
                r = find(rows_, outcome=outcome, configuration=arm, representation=rep)
                interval(ax, ck, name, r, y + 0.1, COL[rep], MARK[rep])
                interval(ax, ck, name, r, y - 0.1, COL["text"], "D", filled=False, keys=PUBLICATION)
                bounds(ax, ck, name, r, y - 0.3)
                ticks.append((y, f"{rep}\n{SHORT[arm]}" if arm == ORDER[1] else SHORT[arm]))
                out.append(row(name, letter, f"{rep} {arm}", r))
                y -= 0.75
            y -= 0.45
        ax.axvline(0, color=COL["text"], linewidth=0.5)
        ax.set_xlabel("Paired change from confirmatory, pp")
        base.style(ax)
        base.tag(fig, ax, letter)
    axes[0].set_yticks([t[0] for t in ticks], [t[1] for t in ticks], fontsize=7)
    caption = (
        f"**{name}.** {SCOPE} Paired change from the confirmatory configuration (alternative minus "
        "confirmatory) in each representation, on questions with both labels known (counts in the "
        "source data). **A**, evidence delivery; **B**, answer correctness. Dots item-weighted, open "
        "diamonds publication-weighted, gold bars the missingness bounds over all 305 questions "
        "(constrained: a reused unresolved label is one unknown on both sides). The full-corpus "
        f"bounds can therefore be narrow. Configurations are shown side by side, not contrasted. {SETTINGS}"
    )
    return fig, name, out, caption


def figure_difference(t, ck):
    name = "alternative_configurations_representation_difference"
    paired = [r for r in t["paired"] if r["analysis"] == "primary"]
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.2))
    fig.subplots_adjust(left=0.13, right=0.98, top=0.88, bottom=0.2, wspace=0.5)
    out, ticks = [], []
    panels = (
        (
            "representation_difference_JATS_minus_PDF",
            "own_pairs",
            "JATS − PDF_DOCLING, pp (own complete pairs)",
        ),
        (
            "change_in_representation_difference",
            "four_cell_set",
            "Change in JATS − PDF_DOCLING, pp",
        ),
    )
    for ax, (quantity, population, label), letter in zip(axes, panels, "AB"):
        y, ticks = 0.0, []
        for outcome in ("delivery", "correctness"):
            for arm in ORDER if quantity.startswith("representation") else ORDER[1:]:
                r = next(
                    x
                    for x in paired
                    if x["outcome"] == outcome
                    and x["quantity"] == quantity
                    and x["configuration"] == arm
                    and (outcome == "correctness" or x["population"] == population)
                )
                interval(ax, ck, name, r, y + 0.1, COL["text"], "o", filled=arm != "confirmatory")
                interval(ax, ck, name, r, y - 0.1, "#7A848D", "D", filled=False, keys=PUBLICATION)
                bounds(ax, ck, name, r, y - 0.3)
                ticks.append(
                    (
                        y,
                        f"{outcome.capitalize()}\n{SHORT[arm]}"
                        if arm == (ORDER if quantity.startswith("representation") else ORDER[1:])[0]
                        else SHORT[arm],
                    )
                )
                out.append(row(name, letter, f"{outcome} {arm}", r))
                y -= 0.75
            y -= 0.45
        ax.axvline(0, color=COL["text"], linewidth=0.5)
        ax.set_xlabel(label, fontsize=7)
        base.style(ax)
        base.tag(fig, ax, letter)
        ax.set_yticks([t[0] for t in ticks], [t[1] for t in ticks], fontsize=7)
    caption = (
        f"**{name}.** {SCOPE} **A**, JATS minus PDF_DOCLING for evidence delivery and for answer "
        "correctness in each configuration, on each configuration's own complete pairs (confirmatory "
        "open). **B**, the change in that difference from the confirmatory configuration, on the "
        "questions with all four labels known (positive: JATS gains relative to PDF_DOCLING). Dots "
        "are item-weighted, open diamonds publication-weighted, gold bars the missingness bounds. "
        "The two panels use different populations (see counts in the source data); an interval "
        f"containing zero is not evidence of equivalence. {SETTINGS}"
    )
    return fig, name, out, caption


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--consolidated", type=Path, required=True)
    args = parser.parse_args(argv)
    tables = {n: load(args.consolidated / f"tables/{n}.csv") for n in ("rates", "paired")}
    out = args.consolidated / "figures"
    out.mkdir(parents=True, exist_ok=False)
    ck, captions, digests = base.Checks(), [], {}
    for draw in (figure_rates, figure_change, figure_difference):
        fig, name, rows, caption = draw(tables, ck)
        base.save(fig, out, name)
        columns = list(dict.fromkeys(k for r in rows for k in r))
        data = out / "source_data" / f"{name}.csv"
        data.parent.mkdir(exist_ok=True)
        with open(data, "x", newline="") as handle:
            writer = csv.DictWriter(handle, columns, restval="")
            writer.writeheader()
            writer.writerows(rows)
        captions.append(caption)
        for path in (out / f"{name}.pdf", out / f"{name}.png", data):
            digests[str(path.relative_to(out))] = base.sha256(path)
    (out / "captions.md").write_text("\n\n".join(captions) + "\n")
    sources = {n: base.sha256(args.consolidated / f"tables/{n}.csv") for n in tables}
    (out / "validation_log.json").write_text(
        json.dumps(
            {
                "all_pass": all(c["pass"] for c in ck.log),
                "checks": len(ck.log),
                "log": ck.log,
                "tables_sha256": sources,
                "outputs_sha256": digests,
            },
            indent=1,
        )
        + "\n"
    )
    (out / "environment.txt").write_text(
        f"command: {shlex.join([sys.executable, *sys.argv])}\npython {platform.python_version()}\n"
        f"matplotlib {matplotlib.__version__}\nnumpy {np.__version__}\n"
    )
    print(f"{len(ck.log)} figure checks passed")


if __name__ == "__main__":
    main()
