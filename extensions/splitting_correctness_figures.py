"""Figures of the splitting-intervention answer correctness, drawn only from statistics.json.

    /usr/bin/python3 extensions/splitting_correctness_figures.py --analysis DIR --out FRESH_DIR

System python3 with matplotlib. Writes vector PDF, 600 dpi PNG, source_data/, captions.md,
validation_log.json and environment.txt. Plotted positions and cell counts are read back from the
drawn artists.
"""

import argparse
import json
import platform
import shlex
import sys
from pathlib import Path

import matplotlib
import numpy as np
import reformulation_figures as base
from reformulation_figures import COL, GRID, MARK, REPS, pp
from splitting_delivery_figures import SETTINGS, bounds, find, interval, row_of

plt = base.plt
SCOPE = "Exploratory post hoc intervention: scientific answer correctness."
WHEN = {"original": "Original", "intervention": "Split"}
PUBLICATION = ("publication_weighted", "pw_ci_low", "pw_ci_high")


def figure_before_after(s, ck):
    name = "correctness_before_after"
    p = s["primary"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.7), gridspec_kw={"width_ratios": [1.15, 1]})
    fig.subplots_adjust(left=0.19, right=0.98, top=0.86, bottom=0.2, wspace=0.55)
    rows, ticks, y = [], [], 0.0
    for rep in REPS:
        for when, shown in WHEN.items():
            r = find(p["rates"], representation=rep, population="marginal", condition=when)
            interval(a, ck, name, r, y, COL[rep], MARK[rep], filled=when == "intervention")
            ticks.append((y, f"{rep}\n{shown} ({r['correct']}/{r['complete']})"))
            rows.append(
                row_of(
                    name,
                    "A",
                    f"{rep} {when}",
                    r,
                    correct=r["correct"],
                    incorrect=r["incorrect"],
                    non_evaluable=r["non_evaluable"],
                    missing=r["missing"],
                )
            )
            y -= 0.7
        y -= 0.4
    a.set_yticks([t[0] for t in ticks], [t[1] for t in ticks])
    a.set_xlabel("Correct answers, % of evaluable")
    a.set_xlim(5 * np.floor((min(100 * r["ci_low"] for r in rows) - 2) / 5), 95)
    base.style(a)
    ticks = []
    for i, rep in enumerate(REPS):
        r = find(p["within"], representation=rep)
        y = -i * 1.2
        interval(b, ck, name, r, y + 0.16, COL[rep], MARK[rep])
        interval(b, ck, name, r, y - 0.12, COL["text"], "D", filled=False, keys=PUBLICATION)
        bounds(b, ck, name, r, y - 0.36)
        b.text(
            100 * r["estimate"],
            y + 0.32,
            f"{pp(r['estimate'])} pp (n={r['complete']})",
            ha="center",
            va="bottom",
            fontsize=7,
        )
        ticks.append((y, rep))
        rows.append(row_of(name, "B", f"{rep} intervention minus original", r))
    b.set_yticks([t[0] for t in ticks], [t[1] for t in ticks])
    b.axvline(0, color=COL["text"], linewidth=0.5)
    b.set_ylim(-1.8, 0.7)
    b.set_xlim(-2, 22)
    b.set_xlabel("Paired change, percentage points")
    base.style(b)
    base.tag(fig, a, "A")
    base.tag(fig, b, "B")
    caption = (
        f"**{name}.** {SCOPE} **A**, marginal correctness among evaluable answers per representation, "
        "original (confirmatory repeat 1, open symbols) and with sentence-aware splitting of oversized "
        "paragraphs (filled); counts are correct/evaluable of 305. The horizontal axis does not start at "
        "zero. **B**, paired intervention-minus-original difference on questions with both labels known: "
        "item-weighted (filled, representation colour), publication-weighted (open diamond) and, in gold, "
        "the missingness bounds over all 305 questions with unresolved labels set to their extremes. "
        f"{SETTINGS} 39 publications; no operational failures."
    )
    return fig, name, rows, caption


CONTRASTS = (
    ("original", "own_pairs", "Original, own complete pairs"),
    ("intervention", "own_pairs", "Splitting, own complete pairs"),
    ("original", "four_cell_set", "Original, four-cell set"),
    ("intervention", "four_cell_set", "Splitting, four-cell set"),
    (None, "four_cell", "Change (splitting − original),\nfour-cell set"),
)


def figure_representation(s, ck):
    name = "correctness_representation_difference"
    c = s["primary"]["contrast"]
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    fig.subplots_adjust(left=0.31, right=0.8, top=0.95, bottom=0.17)
    rows, ticks = [], []
    for y, (when, population, text) in zip((0, -1, -2.4, -3.4, -4.8), CONTRASTS):
        estimand = (
            f"JATS minus PDF_DOCLING, {when}" if when else "change (intervention minus original)"
        )
        r = find(c, estimand=estimand, population=population)
        interval(ax, ck, name, r, y + 0.1, COL["text"], "o", filled=when != "original")
        interval(ax, ck, name, r, y - 0.15, "#7A848D", "D", filled=False, keys=PUBLICATION)
        bounds(ax, ck, name, r, y - 0.36)
        ax.text(
            1.02,
            y,
            f"{pp(r['estimate'])} [{pp(r['ci_low'])}, {pp(r['ci_high'])}]\nn={r['complete']} of {r['planned']}",
            transform=ax.get_yaxis_transform(),
            va="center",
            ha="left",
            fontsize=7,
        )
        ticks.append((y, text))
        rows.append(row_of(name, "", f"{estimand}; {population}", r))
    ax.set_yticks([t[0] for t in ticks], [t[1] for t in ticks])
    ax.axvline(0, color=COL["text"], linewidth=0.5)
    ax.axhline(-4.1, color=GRID, linewidth=0.8)
    ax.set_xlabel(
        "JATS − PDF_DOCLING correctness (rows 1–4); change in that difference (row 5), pp"
    )
    ax.xaxis.label.set_size(7.5)
    base.style(ax)
    caption = (
        f"**{name}.** {SCOPE} JATS minus PDF_DOCLING answer correctness before and after splitting, first "
        "on each condition's own complete pairs, then both on the questions with all four labels known; "
        "the last row is the change on that common set (positive: the JATS deficit narrowed). Circles are "
        "item-weighted with the interval printed at right, diamonds publication-weighted, gold bars the "
        f"missingness bounds (none apply on the four-cell set itself). {SETTINGS} An interval containing "
        "zero is not evidence of equivalence."
    )
    return fig, name, rows, caption


DELIVERY = (
    ("delivered_both", "Delivered at both"),
    ("recovered", "Delivery recovered"),
    ("new_failure", "Delivery newly failed"),
    ("not_delivered_both", "Not delivered at both"),
    ("unresolved_transition", "Delivery unresolved"),
)
ANSWER = (
    ("recovered", "Recovered"),
    ("newly_incorrect", "Newly\nincorrect"),
    ("unchanged_correct", "Correct\nat both"),
    ("unchanged_incorrect", "Incorrect\nat both"),
    ("unresolved_transition", "Unresolved"),
)


def figure_delivery(s, ck):
    name = "delivery_and_correctness_transitions"
    table = s["primary"]["delivery_by_correctness"]
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.7), sharey=True)
    fig.subplots_adjust(left=0.22, right=0.99, top=0.76, bottom=0.03, wspace=0.08)
    rows = []
    for ax, rep, letter in zip(axes, REPS, "AB"):
        counts = []
        for kind, _ in DELIVERY:
            r = find(table, representation=rep, delivery_transition=kind)
            counts.append([r[k] for k, _ in ANSWER])
            rows.append({"figure": name, **r, "n": sum(counts[-1])})
        counts = np.array(counts)
        total = counts.sum(axis=1, keepdims=True)
        share = np.divide(counts, total, out=np.zeros(counts.shape), where=total > 0)
        image = ax.imshow(
            share,
            cmap=matplotlib.colors.LinearSegmentedColormap.from_list("rep", ["white", COL[rep]]),
            vmin=0,
            vmax=1,
            aspect="auto",
        )
        ck.close(name, f"{rep} shading", image.get_array(), share)
        for i, row in enumerate(counts):
            for j, n in enumerate(row):
                text = ax.text(
                    j,
                    i,
                    str(n),
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color="white" if share[i, j] > 0.55 else COL["text"],
                )
                ck.ok(name, f"{rep} cell {i},{j}", int(text.get_text()) == n)
        ck.ok(name, f"{rep} cells sum to 305", counts.sum() == 305)
        ax.set_xticks(range(len(ANSWER)), [t for _, t in ANSWER], fontsize=6.5)
        ax.xaxis.tick_top()
        ax.tick_params(length=0)
        ax.set_title(f"{letter}   {rep}", fontsize=8, fontweight="bold", pad=8)
        for spine in ax.spines.values():
            spine.set_visible(False)
    labels = []
    for kind, text in DELIVERY:
        n = [
            next(
                r["n"]
                for r in rows
                if r["representation"] == rep and r["delivery_transition"] == kind
            )
            for rep in REPS
        ]
        labels.append(f"{text}\n(n={n[0]} | {n[1]})")
    axes[0].set_yticks(range(len(DELIVERY)), labels, fontsize=7)
    caption = (
        f"**{name}.** {SCOPE} Questions cross-classified by reviewed evidence-delivery transition (rows) "
        "and answer-correctness transition (columns) between the original and the split configuration. "
        "Cells give counts of 305 per representation; shading is the share within a row, so rows with few "
        "questions look saturated. Row totals are JATS | PDF_DOCLING. Descriptive correspondence only: "
        "delivery and correctness are confounded by question difficulty and were judged on different "
        "occasions. This is not causal mediation."
    )
    return fig, name, rows, caption


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    source = args.analysis / "statistics.json"
    s = json.loads(source.read_bytes())
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    (out / "source_data").mkdir()
    ck, captions, digests = base.Checks(), [], {}
    for draw in (figure_before_after, figure_representation, figure_delivery):
        fig, name, rows, caption = draw(s, ck)
        base.save(fig, out, name)
        columns = list(dict.fromkeys(k for r in rows for k in r))
        data = out / "source_data" / f"{name}.csv"
        with open(data, "x", newline="") as handle:
            writer = base.csv.DictWriter(handle, columns, restval="")
            writer.writeheader()
            writer.writerows(rows)
        captions.append(caption)
        for path in (out / f"{name}.pdf", out / f"{name}.png", data):
            digests[str(path.relative_to(out))] = base.sha256(path)
    (out / "captions.md").write_text("\n\n".join(captions) + "\n")
    (out / "validation_log.json").write_text(
        json.dumps(
            {
                "all_pass": all(c["pass"] for c in ck.log),
                "checks": len(ck.log),
                "log": ck.log,
                "statistics_sha256": base.sha256(source),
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
