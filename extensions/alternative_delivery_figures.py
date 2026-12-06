"""Figures of one alternative configuration's evidence delivery, drawn only from statistics.json.

    /usr/bin/python3 extensions/alternative_delivery_figures.py --analysis DIR

System python3 with matplotlib. Writes DIR/figures: vector PDF, 600 dpi PNG, source_data/,
captions.md, validation_log.json and environment.txt. Plotted positions and bar segments are read
back from the drawn artists.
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
REFERENCE = "confirmatory"
# configuration -> (label, brief label, long name, first figure's file name)
CONFIGURATIONS = {
    "chunk_robustness": (
        "192-token limit",
        "192-token",
        "192-token chunk-size limit",
        "delivery_confirmatory_and_chunk_limit",
    ),
    "dense_robustness": (
        "Dense BGE",
        "dense BGE",
        "dense BGE retrieval configuration",
        "delivery_confirmatory_and_dense_retrieval",
    ),
    "scope_robustness": (
        "Full-corpus BM25",
        "full-corpus",
        "full-corpus BM25 configuration",
        "delivery_confirmatory_and_full_corpus",
    ),
}
PUBLICATION = ("publication_weighted", "pw_ci_low", "pw_ci_high")
# correctness transition -> (label, fill, hatch); text and edge keep the identity without colour
KINDS = (
    ("lost", "correct → incorrect", "#B4533C", ""),
    ("gained", "incorrect → correct", "#3E6FA8", "////"),
    ("correct_both", "correct in both", "#8C969E", ""),
    ("incorrect_both", "incorrect in both", "#E9EDF0", ""),
    ("unknown_transition", "not evaluable", "#C4A052", ""),
)
GROUPS = (
    ("delivered_both", "Delivered in both"),
    ("new_failure", "Delivery lost"),
    ("recovered", "Delivery gained"),
    ("not_delivered_both", "Delivered in neither"),
    ("unresolved_transition", "Delivery unresolved"),
)


def scope(short: str) -> str:
    return f"Exploratory and retrospective: evidence delivery, {short} against confirmatory."


def figure_delivery(s, ck):
    arm = s["configuration"]
    short, brief, long, name = CONFIGURATIONS[arm]
    p = s["primary"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.7), gridspec_kw={"width_ratios": [1.15, 1]})
    fig.subplots_adjust(left=0.23, right=0.98, top=0.86, bottom=0.2, wspace=0.55)
    rows, ticks, y = [], [], 0.0
    for rep in REPS:
        for config, shown in ((REFERENCE, "Confirmatory"), (arm, short)):
            r = find(p["rates"], representation=rep, configuration=config)
            interval(a, ck, name, r, y, COL[rep], MARK[rep], filled=config == arm)
            ticks.append((y, f"{rep}\n{shown} ({r['delivered']}/{r['complete']})"))
            rows.append(
                row_of(
                    name,
                    "A",
                    f"{rep} {config}",
                    r,
                    delivered=r["delivered"],
                    not_delivered=r["not_delivered"],
                    unresolved=r["unresolved"],
                )
            )
            y -= 0.7
        y -= 0.4
    a.set_yticks([t[0] for t in ticks], [t[1] for t in ticks], fontsize=7)
    a.set_xlabel("Evidence delivered, % of evaluable")
    low = min(100 * r["ci_low"] for r in rows)
    a.set_xlim(max(0, 5 * np.floor((low - 2) / 5)), 100.5)
    base.style(a)
    ticks, extremes, highs = [], [], []
    for i, rep in enumerate(REPS):
        r = find(p["within_change"], representation=rep)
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
        extremes += [100 * r["ci_low"], 100 * r["bound_low"], 100 * r["pw_ci_low"]]
        highs += [100 * r["ci_high"], 100 * r["bound_high"], 100 * r["pw_ci_high"]]
        rows.append(row_of(name, "B", f"{rep} {brief} minus confirmatory", r))
    b.set_yticks([t[0] for t in ticks], [t[1] for t in ticks], fontsize=7)
    b.axvline(0, color=COL["text"], linewidth=0.5)
    b.set_ylim(-1.8, 0.7)
    b.set_xlim(5 * np.floor((min(extremes) - 8) / 5), max(5, 5 * np.ceil((max(highs) + 4) / 5)))
    b.set_xlabel("Paired change, percentage points")
    base.style(b)
    base.tag(fig, a, "A")
    base.tag(fig, b, "B")
    caption = (
        f"**{name}.** {scope(short)} **A**, delivery among evaluable observations per representation, "
        f"confirmatory configuration (open symbols) and {long} (filled); counts "
        "are delivered/evaluable of 305. The horizontal axis does not start at zero. **B**, paired "
        f"{brief}-minus-confirmatory difference on questions with both labels known: item-weighted "
        "(filled, representation colour), publication-weighted (open diamond) and, in gold, the "
        f"missingness bounds over all 305 questions. {SETTINGS} 39 publications."
    )
    return fig, name, rows, caption


def contrasts(arm: str) -> tuple:
    brief = CONFIGURATIONS[arm][1]
    return (
        (REFERENCE, "own_pairs", "Confirmatory, own pairs"),
        (arm, "own_pairs", f"{brief[0].upper()}{brief[1:]}, own pairs"),
        (REFERENCE, "four_cell_set", "Confirmatory, four-cell set"),
        (arm, "four_cell_set", f"{brief[0].upper()}{brief[1:]}, four-cell set"),
        (None, "change", f"Change ({brief} −\nconfirmatory), four-cell set"),
    )


def figure_difference(s, ck):
    name = "delivery_representation_difference"
    arm, p = s["configuration"], s["primary"]
    short = CONFIGURATIONS[arm][0]
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    fig.subplots_adjust(left=0.31, right=0.8, top=0.95, bottom=0.17)
    rows, ticks = [], []
    for y, (config, population, text) in zip((0, -1, -2.4, -3.4, -4.8), contrasts(arm)):
        r = (
            p["change_in_representation_difference"]
            if config is None
            else find(p["representation_difference"], configuration=config, population=population)
        )
        interval(ax, ck, name, r, y + 0.1, COL["text"], "o", filled=config != REFERENCE)
        interval(ax, ck, name, r, y - 0.15, "#7A848D", "D", filled=False, keys=PUBLICATION)
        bounds(ax, ck, name, r, y - 0.36)
        ax.text(
            1.02,
            y,
            f"{pp(r['estimate'])} [{pp(r['ci_low'])}, {pp(r['ci_high'])}]\n"
            f"n={r['complete']} of {r['planned']}",
            transform=ax.get_yaxis_transform(),
            va="center",
            ha="left",
            fontsize=7,
        )
        ticks.append((y, text))
        rows.append(row_of(name, "", text.replace("\n", " "), r))
    ax.set_yticks([t[0] for t in ticks], [t[1] for t in ticks], fontsize=7)
    ax.axvline(0, color=COL["text"], linewidth=0.5)
    ax.axhline(-4.1, color=GRID, linewidth=0.8)
    ax.set_xlabel("JATS − PDF_DOCLING delivery (rows 1–4); change in it (row 5), pp")
    base.style(ax)
    caption = (
        f"**{name}.** {scope(short)} JATS minus PDF_DOCLING evidence delivery in each configuration, "
        "first on its own complete pairs, then both on the questions with all four labels known; "
        "the last row is the change on that common set (positive: JATS gains relative to "
        "PDF_DOCLING). Circles are item-weighted with the interval printed at right, diamonds "
        "publication-weighted, gold bars the missingness bounds over the planned questions of the "
        "row (own pairs and change: all 305; four-cell rows: that set); a bar has no width, and is "
        "not visible, where no label in the row is unresolved. "
        f"{SETTINGS} An interval containing zero is not evidence of equivalence."
    )
    return fig, name, rows, caption


def figure_correspondence(s, ck):
    name = "delivery_and_correctness_transitions"
    short, brief = CONFIGURATIONS[s["configuration"]][:2]
    summary = s["primary"]["transition_correctness_summary"]
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.9), sharey=True)
    fig.subplots_adjust(left=0.2, right=0.97, top=0.74, bottom=0.15, wspace=0.16)
    rows = []
    ys = [-i for i in range(len(GROUPS))]
    top = max(r["questions"] for r in summary)
    for ax, rep, letter in zip(axes, REPS, "AB"):
        for y, (group, _) in zip(ys, GROUPS):
            r = find(summary, representation=rep, delivery_transition=group)
            left = 0
            for key, _, colour, hatch in KINDS:
                bar = ax.barh(
                    [y],
                    [r[key]],
                    left=left,
                    height=0.62,
                    color=colour,
                    hatch=hatch,
                    edgecolor="white",
                    linewidth=0.8,
                )
                ck.close(
                    name,
                    f"{rep} {group} {key}",
                    [bar[0].get_x(), bar[0].get_width()],
                    [left, r[key]],
                )
                if r[key] >= 0.09 * top:
                    ax.text(
                        left + r[key] / 2,
                        y,
                        str(r[key]),
                        ha="center",
                        va="center",
                        fontsize=6.5,
                        color=COL["text"] if key == "incorrect_both" else "white",
                        bbox={"facecolor": colour, "edgecolor": "none", "pad": 0.5},
                    )
                left += r[key]
            ck.ok(name, f"{rep} {group} segments sum to the questions", left == r["questions"])
            ax.text(left + top * 0.025, y, f"n={left}", va="center", fontsize=7)
            rows.append({"figure": name, **r})
        ax.set_xlim(0, top * 1.2)
        ax.set_title(rep, fontsize=8)
        ax.set_xlabel("Questions")
        base.style(ax)
        base.tag(fig, ax, letter)
    axes[0].set_yticks(ys, [t for _, t in GROUPS], fontsize=7)
    handles = [
        matplotlib.patches.Patch(facecolor=c, hatch=h, edgecolor="white", label=t)
        for _, t, c, h in KINDS
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=3,
        fontsize=7,
        bbox_to_anchor=(0.56, 1.0),
        title=f"Answer correctness, confirmatory → {brief}",
        title_fontsize=7,
    )
    caption = (
        f"**{name}.** {scope(short)} Questions grouped by their delivery transition from the confirmatory "
        f"to the {brief} configuration, split by the answer-correctness transition of the same "
        "question, per representation (305 each). Counts under about a tenth of the longest bar are "
        "not printed; all are in the source data. Descriptive correspondence only: item difficulty "
        "confounds it, and no mediated or causal share is estimated."
    )
    return fig, name, rows, caption


def figure_full_corpus(s, ck):
    """Full-corpus-specific findings: where the evidence was not delivered, and chunk provenance."""
    name = "full_corpus_wrong_paper_and_chunk_share"
    p = s["primary"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.5), gridspec_kw={"width_ratios": [1, 1.1]})
    fig.subplots_adjust(left=0.2, right=0.97, top=0.86, bottom=0.22, wspace=0.55)
    rows, ticks = [], []
    for i, rep in enumerate(REPS):
        r = find(p["wrong_paper"], representation=rep)
        y = -i * 1.1
        ck.ok(
            name,
            f"{rep} wrong plus within paper equals not delivered",
            r["wrong_paper"] + r["within_paper"] == r["not_delivered"],
        )
        if r["not_delivered"]:
            interval(a, ck, name, r, y + 0.12, COL[rep], MARK[rep])
            interval(a, ck, name, r, y - 0.12, COL["text"], "D", filled=False, keys=PUBLICATION)
            bounds(a, ck, name, r, y - 0.34)
        a.text(
            0.5,
            y + 0.4,
            f"{r['wrong_paper']} of {r['not_delivered']}",
            transform=a.get_yaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=7,
        )
        ticks.append((y, rep))
        rows.append(
            {
                "figure": name,
                "panel": "A",
                "label": rep,
                **{k: r[k] for k in r if k != "representation"},
            }
        )
    a.set_yticks([t[0] for t in ticks], [t[1] for t in ticks], fontsize=7)
    a.set_xlim(-2, 102)
    a.set_ylim(-1.9, 0.9)
    a.set_xlabel("Not delivered with no chunk from the item's publication, %")
    base.style(a)
    ticks = []
    for i, rep in enumerate(REPS):
        y = -i * 1.1
        for unit, offset, filled, marker in (
            ("context", 0.12, True, MARK[rep]),
            ("chunk", -0.14, False, "D"),
        ):
            r = find(p["designated_chunk_share"], representation=rep, unit=unit)
            interval(
                b,
                ck,
                name,
                r,
                y + offset,
                COL[rep] if filled else COL["text"],
                marker,
                filled=filled,
            )
            rows.append(
                {
                    "figure": name,
                    "panel": "B",
                    "label": f"{rep} {unit}",
                    **{k: r[k] for k in r if k != "representation"},
                }
            )
        ctx = find(p["designated_chunk_share"], representation=rep, unit="context")
        ticks.append((y, f"{rep}\n(empty: {ctx['empty_contexts']}, n={ctx['planned']})"))
    b.set_yticks([t[0] for t in ticks], [t[1] for t in ticks], fontsize=7)
    b.set_ylim(-1.9, 0.9)
    b.set_xlim(-2, 102)
    b.set_xlabel("Included chunks from the item's publication, %")
    base.style(b)
    base.tag(fig, a, "A")
    base.tag(fig, b, "B")
    caption = (
        f"**{name}.** {scope('full-corpus')} **A**, share of the not-delivered observations in which no included "
        "chunk comes from the item's publication (wrong paper; the remainder are within-paper misses), "
        "item-weighted with its interval (filled), publication-weighted (open diamond) and, in gold, "
        "the bounds over unresolved labels, with the count printed above each row. "
        "**B**, share of included chunks from the item's publication over all non-empty contexts: the "
        "per-context mean (primary, filled) and the pooled share (secondary, open diamond); empty "
        f"contexts and the non-empty denominator are in the row labels. {SETTINGS}"
    )
    return fig, name, rows, caption


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis", type=Path, required=True)
    args = parser.parse_args(argv)
    source = args.analysis / "results/statistics.json"
    s = json.loads(source.read_bytes())
    if s["configuration"] not in CONFIGURATIONS:
        raise SystemExit("no captions for this configuration")
    out = args.analysis / "figures"
    out.mkdir(parents=True, exist_ok=False)
    ck, captions, digests = base.Checks(), [], {}
    draws = [figure_delivery, figure_difference, figure_correspondence]
    if s["configuration"] == "scope_robustness":
        draws.append(figure_full_corpus)
    for draw in draws:
        fig, name, rows, caption = draw(s, ck)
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
