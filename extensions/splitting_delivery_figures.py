"""Splitting-intervention delivery figures, drawn only from the closure's statistics.json (system python3, matplotlib).

    /usr/bin/python3 extensions/splitting_delivery_figures.py --closure DIR

Writes DIR/figures: vector PDF, 600 dpi PNG, source_data/, captions.md, validation_log.json,
environment.txt. Plotted positions are read back from the drawn artists.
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

plt = base.plt
SCOPE = "Exploratory post hoc intervention: evidence delivery only (no answers generated)."
WHEN = {"baseline": "Original", "intervention": "Split"}
SETTINGS = (
    "Intervals are 95% whole-publication percentile bootstrap intervals (10,000 resamples, seed "
    "1572911995), descriptive only. Unresolved labels are excluded from complete-case estimates."
)


def find(rows, **want):
    (hit,) = [r for r in rows if all(r[k] == v for k, v in want.items())]
    return hit


def interval(
    ax, ck, name, r, y, colour, marker, filled=True, keys=("estimate", "ci_low", "ci_high")
):
    est, lo, hi = (100 * r[k] for k in keys)
    line = ax.hlines(y, lo, hi, color=colour, linewidth=1.2)
    dot = ax.plot(
        [est],
        [y],
        marker=marker,
        color=colour,
        markersize=5,
        linestyle="none",
        markerfacecolor=colour if filled else "white",
    )[0]
    ck.close(name, f"interval at y={y:.2f}", base.hseg(line)[0][:2], (lo, hi))
    ck.close(name, f"point at y={y:.2f}", dot.get_xdata(), [est])


def bounds(ax, ck, name, r, y):
    line = ax.hlines(
        y, 100 * r["bound_low"], 100 * r["bound_high"], color=COL["unresolved"], linewidth=3
    )
    ck.close(
        name,
        f"bounds at y={y:.2f}",
        base.hseg(line)[0][:2],
        (100 * r["bound_low"], 100 * r["bound_high"]),
    )


def row_of(figure, panel, label, r, **extra):
    keys = (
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
    return {"figure": figure, "panel": panel, "label": label, **extra, **{k: r[k] for k in keys}}


def figure_rates(s, out, ck):
    name = "fig_delivery_before_after"
    p = s["primary"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.7), gridspec_kw={"width_ratios": [1.15, 1]})
    fig.subplots_adjust(left=0.19, right=0.98, top=0.86, bottom=0.2, wspace=0.55)
    rows, ticks = [], []
    y = 0.0
    for rep in REPS:
        for when, when_label in WHEN.items():
            r = find(p["rates"], representation=rep, population="marginal_evaluable", when=when)
            interval(a, ck, name, r, y, COL[rep], MARK[rep], filled=when == "intervention")
            ticks.append((y, f"{rep}\n{when_label} ({r['delivered']}/{r['complete']})"))
            rows.append(
                row_of(
                    name,
                    "A",
                    f"{rep} {when}",
                    r,
                    delivered=r["delivered"],
                    not_delivered=r["not_delivered"],
                    unresolved=r["unresolved"],
                )
            )
            y -= 0.7
        y -= 0.4
    a.set_yticks([t[0] for t in ticks], [t[1] for t in ticks])
    a.set_xlabel("Evidence delivered, % of evaluable")
    low = min(100 * r["ci_low"] for r in rows)
    a.set_xlim(5 * np.floor((low - 2) / 5), 100.5)
    base.style(a)
    ticks = []
    for i, rep in enumerate(REPS):
        r = find(p["within"], representation=rep)
        y = -i * 1.2
        interval(b, ck, name, r, y + 0.16, COL[rep], MARK[rep])
        interval(
            b,
            ck,
            name,
            r,
            y - 0.12,
            COL["text"],
            "D",
            filled=False,
            keys=("publication_weighted", "pw_ci_low", "pw_ci_high"),
        )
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
    b.set_xlabel("Paired change, percentage points")
    base.style(b)
    base.tag(fig, a, "A")
    base.tag(fig, b, "B")
    caption = (
        f"**{name}.** {SCOPE} **A**, evidence delivery among evaluable observations per representation, "
        "original (open symbols) and with sentence-aware splitting of oversized paragraphs (filled); "
        "counts are delivered/evaluable of 305. The horizontal axis does not start at zero. "
        "**B**, paired intervention-minus-original difference on questions with both labels known: "
        "item-weighted (filled, representation colour), publication-weighted (open diamond) and, in gold, "
        "the missingness bounds over all 305 questions with an unresolved label on an identical context "
        f"treated as one unknown. {SETTINGS} 39 publications."
    )
    return fig, name, rows, caption


def figure_transitions(s, out, ck):
    name = "fig_transitions"
    p = s["primary"]
    fig, ax = plt.subplots(figsize=(6.5, 2.0))
    fig.subplots_adjust(left=0.25, right=0.98, top=0.8, bottom=0.25)
    rows = []
    t = {rep: find(p["transitions"], representation=rep, subset="all") for rep in REPS}
    top = max(max(v["recovered"], v["new_failure"]) for v in t.values())
    for i, rep in enumerate(REPS):
        v = t[rep]
        bars = ax.barh(
            [-i, -i],
            [v["recovered"], -v["new_failure"]],
            height=0.55,
            color=[COL[rep], "white"],
            edgecolor=COL[rep],
            linewidth=0.9,
            hatch=None,
        )
        ck.close(
            name,
            f"{rep} bar widths",
            [x.get_width() for x in bars],
            [v["recovered"], -v["new_failure"]],
        )
        ax.text(
            v["recovered"] + top * 0.015,
            -i,
            f"{v['recovered']} recovered",
            va="center",
            ha="left",
            fontsize=7.5,
        )
        ax.text(
            -v["new_failure"] - top * 0.015,
            -i,
            f"{v['new_failure']} new failures",
            va="center",
            ha="right",
            fontsize=7.5,
        )
        rows.append(
            {
                "figure": name,
                "representation": rep,
                **{
                    k: v[k]
                    for k in (
                        "n",
                        "delivered_both",
                        "not_delivered_both",
                        "recovered",
                        "new_failure",
                        "unresolved_transition",
                    )
                },
            }
        )
    ax.set_yticks(
        [0, -1],
        [
            f"{r}\nboth delivered {t[r]['delivered_both']}\nboth not {t[r]['not_delivered_both']}; unresolved {t[r]['unresolved_transition']}"
            for r in REPS
        ],
        fontsize=7,
    )
    ax.axvline(0, color=COL["text"], linewidth=0.6)
    ax.set_xlim(-top * 0.75, top * 1.35)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{abs(x):.0f}"))
    ax.set_xlabel("Questions (of 305 per representation)")
    ax.set_title(
        "← delivered originally, lost            not delivered originally, gained →", fontsize=7.5
    )
    base.style(ax)
    caption = (
        f"**{name}.** {SCOPE} Matched question-level transitions between the original and the split "
        "configuration. Open bars to the left are delivered originally and not delivered after splitting; "
        "filled bars to the right are the reverse. Questions delivered under both, under neither, or with "
        "an unresolved label at either time are counted beside each representation. The five counts sum to 305."
    )
    return fig, name, rows, caption


CONTRASTS = (
    ("baseline_own_pairs", "Original, own complete pairs"),
    ("intervention_own_pairs", "Splitting, own complete pairs"),
    ("baseline_four_cell_set", "Original, four-cell set"),
    ("intervention_four_cell_set", "Splitting, four-cell set"),
    ("change_four_cell", "Change (splitting − original),\nfour-cell set"),
)


def figure_contrast(s, out, ck):
    name = "fig_representation_contrast"
    c = s["primary"]["contrast"]
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    fig.subplots_adjust(left=0.31, right=0.8, top=0.95, bottom=0.17)
    rows, ticks = [], []
    for y, (key, text) in zip((0, -1, -2.4, -3.4, -4.8), CONTRASTS):
        r = c[key]
        interval(ax, ck, name, r, y + 0.1, COL["text"], "o", filled=not key.startswith("baseline"))
        interval(
            ax,
            ck,
            name,
            r,
            y - 0.15,
            "#7A848D",
            "D",
            filled=False,
            keys=("publication_weighted", "pw_ci_low", "pw_ci_high"),
        )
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
        rows.append(row_of(name, "", key, r))
    ax.set_yticks([t[0] for t in ticks], [t[1] for t in ticks])
    ax.axvline(0, color=COL["text"], linewidth=0.5)
    ax.axhline(-4.1, color=GRID, linewidth=0.8)
    ax.set_xlabel("JATS − PDF_DOCLING delivery (rows 1–4); change in that contrast (row 5), pp")
    base.style(ax)
    caption = (
        f"**{name}.** {SCOPE} JATS minus PDF_DOCLING evidence delivery before and after splitting, first "
        "on each condition's own complete pairs, then both on the questions with all four labels known; "
        "the last row is the change on that common set (positive: the JATS deficit narrowed). Circles are "
        "item-weighted with the interval printed at right, diamonds publication-weighted, gold bars the "
        "missingness bounds over all 305 questions with unresolved labels on identical contexts shared "
        f"between conditions. {SETTINGS} An interval containing zero is not evidence of equivalence."
    )
    return fig, name, rows, caption


STEPS = (
    ("cases", "All diagnosed index failures"),
    ("any_cited_text_indexed", "Some cited paragraph text indexed"),
    ("cited_fragment_in_top20", "A cited fragment in top 20"),
    ("cited_fragment_in_context", "A cited fragment in context"),
    ("no_cited_fragment_in_context", "No cited fragment in context"),
)


def figure_index(s, out, ck):
    name = "fig_index_failure_recovery"
    path = s["primary"]["index_failures"]["recovery_path"]
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.7), sharey=True)
    fig.subplots_adjust(left=0.3, right=0.97, top=0.82, bottom=0.17, wspace=0.18)
    rows = []
    ys = (0, -1, -2, -3, -4.4)
    top = max(r["n"] for r in path if r["representation"] in REPS)
    for ax, rep, letter in zip(axes, REPS, "AB"):
        for y, (key, _) in zip(ys, STEPS):
            r = find(path, representation=rep, group=key)
            left = 0
            for status, colour in (
                ("delivered", COL[rep]),
                ("not_delivered", COL["neutral"]),
                ("unresolved", COL["unresolved"]),
            ):
                bar = ax.barh(
                    [y],
                    [r[status]],
                    left=left,
                    height=0.62,
                    color=colour,
                    edgecolor=COL["text"],
                    linewidth=0.3,
                )
                ck.close(
                    name,
                    f"{rep} {key} {status}",
                    [bar[0].get_x(), bar[0].get_width()],
                    [left, r[status]],
                )
                left += r[status]
            ck.ok(name, f"{rep} {key} statuses sum to n", left == r["n"])
            ax.text(r["n"] + top * 0.03, y, f"{r['delivered']}/{r['n']}", va="center", fontsize=7)
            rows.append({"figure": name, **r})
        ax.set_xlim(0, top * 1.28)
        ax.set_title(rep, fontsize=8)
        ax.set_xlabel("Cases")
        base.style(ax)
        base.tag(fig, ax, letter)
    axes[0].set_yticks(ys, [t for _, t in STEPS])
    handles = [
        matplotlib.patches.Patch(facecolor=c, edgecolor=COL["text"], linewidth=0.3, label=t)
        for t, c in (
            ("delivered (JATS)", COL["JATS"]),
            ("delivered (PDF_DOCLING)", COL["PDF_DOCLING"]),
            ("not delivered", COL["neutral"]),
            ("unresolved", COL["unresolved"]),
        )
    ]
    fig.legend(handles=handles, loc="upper center", ncol=4, fontsize=7, bbox_to_anchor=(0.6, 1.0))
    caption = (
        f"**{name}.** {SCOPE} Delivery after splitting among the index-stage failures classified in the approved evidence-loss mechanism analysis "
        "(48 JATS, 14 PDF_DOCLING; all not delivered originally). Rows 2–4 are subsets defined "
        "computationally from the fragments of the cited oversized paragraphs; they are not mutually "
        "exclusive stages of a causal model. Labels give delivered/cases. The cases were selected because "
        "they failed, so they can only stay or improve: this is not an estimate of the intervention effect "
        "and is not mediation. A cited fragment in context need not contain the required sentence, and "
        "delivery can arise from other changes in ranking and packing."
    )
    return fig, name, rows, caption


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--closure", type=Path, required=True)
    args = parser.parse_args(argv)
    source = args.closure / "results/statistics.json"
    s = json.loads(source.read_bytes())
    out = args.closure / "figures"
    out.mkdir(parents=True, exist_ok=False)
    ck, captions, digests = base.Checks(), [], {}
    for draw in (figure_rates, figure_transitions, figure_contrast, figure_index):
        fig, name, rows, caption = draw(s, out, ck)
        base.save(fig, out, name)
        columns = list(dict.fromkeys(k for r in rows for k in r))
        data = out / "source_data" / f"{name}.csv"
        data.parent.mkdir(exist_ok=True)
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
