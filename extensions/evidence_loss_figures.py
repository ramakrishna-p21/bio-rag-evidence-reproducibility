"""Evidence-loss mechanism figures, drawn only from validated mechanism tables (no statistics recomputed).

    python3 extensions/evidence_loss_figures.py [--mechanism DIR]

System python3 with matplotlib and numpy only. Style follows reformulation_figures.py. Plotted values are read back
from the drawn artists and compared with the source tables; a mismatch stops the run.
"""

import argparse
import csv
import json
import platform
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reformulation_figures as base

plt = base.plt
import locations as L
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

COL, GRID, BASE, REPS = base.COL, base.GRID, base.BASE, base.REPS
NAME = {"JATS": "JATS", "PDF_DOCLING": "PDF_DOCLING"}
# category -> (label, face colour, hatch)
CATS = {
    "index": ("Index: all identified sufficient\nroutes excluded", "#2F3A45", ""),
    "assembly": ("Assembly: indexed route\nomitted from context", "#9AA7B3", ""),
    "not_determined": ("Mechanism not determined", "white", "////"),
    "unresolved": ("Stage B unresolved\n(not mechanism-reviewed)", COL["unresolved"], ""),
}


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        out / f"{name}.pdf",
        metadata={
            "Creator": "evidence_loss_figures.py",
            "Producer": "matplotlib",
            "CreationDate": None,
            "ModDate": None,
        },
        bbox_inches="tight",
        pad_inches=0.08,
    )
    fig.savefig(
        out / f"{name}.png",
        dpi=600,
        metadata={"Software": None},
        bbox_inches="tight",
        pad_inches=0.08,
    )
    plt.close(fig)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as h:
        w = csv.DictWriter(h, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def fig_stages(P, out, ck):
    rows = base.read_csv(P / "tables/eligible_305_partition.csv")
    v = {(r["representation"], r["observation_category"]): int(r["count"]) for r in rows}

    def n(rep, c):
        return v[
            rep,
            "stage_b_unresolved_not_mechanism_reviewed"
            if c == "unresolved"
            else f"confirmed_failure:{c}",
        ]

    for rep in REPS:  # categories absent from the plot must be empty
        ck.ok(
            "fig1",
            f"{rep}: no canonical/retrieval/rendering diagnoses",
            all(
                v[rep, f"confirmed_failure:{c}"] == 0
                for c in ("canonical", "retrieval", "rendering_faithfulness")
            ),
        )
    fig, (a, b) = plt.subplots(2, 1, figsize=(6.5, 3.7), gridspec_kw={"hspace": 0.95})
    src = []
    for ax, cats, letter in (
        (a, list(CATS), "a"),
        (b, [c for c in CATS if c != "unresolved"], "b"),
    ):
        drawn = {}
        for y, rep in enumerate(REPS[::-1]):
            failures = sum(n(rep, c) for c in cats if c != "unresolved")
            den = 305 if letter == "a" else failures
            left = 0.0
            for c in cats:
                w = 100 * n(rep, c) / den
                _, face, hatch = CATS[c]
                bar = ax.barh(
                    y,
                    w,
                    left=left,
                    height=0.62,
                    color=face,
                    hatch=hatch,
                    edgecolor=COL["text"],
                    linewidth=0.4,
                )
                drawn[rep, c] = bar.patches[0]
                if w < 3 and n(rep, c):
                    ax.text(
                        left + w / 2,
                        y + 0.34,
                        str(n(rep, c)),
                        ha="center",
                        va="bottom",
                        fontsize=BASE - 1.5,
                    )
                if w >= 3:
                    ax.text(
                        left + w / 2,
                        y,
                        str(n(rep, c)),
                        ha="center",
                        va="center",
                        fontsize=BASE - 1,
                        color="white" if c == "index" else COL["text"],
                        bbox={"fc": "white", "ec": "none", "pad": 0.6} if hatch else None,
                    )
                left += w
                src.append(
                    {
                        "panel": letter,
                        "representation": rep,
                        "category": c,
                        "count": n(rep, c),
                        "denominator": den,
                        "percent": round(w, 3),
                    }
                )
            total = (
                f"{failures} confirmed + {n(rep, 'unresolved')} unresolved"
                if letter == "a"
                else f"n = {failures}"
            )
            if letter == "a":
                ax.text(left + 0.5, y, total, va="center", ha="left", fontsize=BASE - 1)
            else:
                ax.text(101.5, y, total, va="center", ha="left", fontsize=BASE - 1)
        ax.set_yticks(range(2))
        ax.set_yticklabels([NAME[r] for r in REPS[::-1]])
        base.style(ax, "x")
        ck.close(
            "fig1",
            f"panel {letter}: bar widths equal counts / denominator",
            [p.get_width() for p in drawn.values()],
            [
                100 * n(r, c) / (305 if letter == "a" else sum(n(r, k) for k in cats))
                for r, c in drawn
            ],
        )
    a.set_xlim(0, 36)
    a.set_xlabel(
        "Share of all 305 eligible questions per representation (%); delivered observations not drawn"
    )
    b.set_xlim(0, 100)
    b.set_xlabel("Share of confirmed delivery failures within the representation (%)")
    a.set_title("a   All eligible observations", loc="left", fontsize=BASE, fontweight="bold")
    b.set_title(
        "b   Confirmed delivery failures only", loc="left", fontsize=BASE, fontweight="bold"
    )
    fig.legend(
        handles=[
            Patch(facecolor=f, hatch=h, edgecolor=COL["text"], linewidth=0.4, label=lab)
            for lab, f, h in CATS.values()
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.04),
        ncol=4,
        fontsize=BASE - 1.5,
        handlelength=1.4,
        columnspacing=1.0,
    )
    save(fig, out, "fig_mechanism_by_representation")
    write_csv(out / "source_data/fig_mechanism_by_representation.csv", src)


def fig_units(P, out, ck):
    rows = base.read_csv(P / "units/excluded_units_deduplicated.csv")
    fig, ax = plt.subplots(figsize=(6.5, 2.5))
    kinds = {"paragraph": "o", "table_row": "s", "caption": "D"}
    ck.ok("fig2", "every unit kind has a marker", {r["unit_kind"] for r in rows} <= set(kinds))
    plotted, src = [], []
    for y, rep in enumerate(REPS[::-1]):
        s = sorted(
            (r for r in rows if r["representation"] == rep),
            key=lambda r: (int(r["bge_tokens"]), r["unit_id"]),
        )
        # deterministic beeswarm on the log axis
        placed = []
        for r in s:
            x = np.log10(int(r["bge_tokens"]))
            for k in range(60):
                off = ((k + 1) // 2) * (1 if k % 2 else -1) * 0.085
                if all(abs(x - px) > 0.017 or abs(off - po) > 0.08 for px, po in placed):
                    break
            placed.append((x, off))
            full = r["strongest_case_scope"] == "all_routes_lost"
            sc = ax.scatter(
                int(r["bge_tokens"]),
                y + off,
                marker=kinds[r["unit_kind"]],
                s=22,
                linewidths=0.8,
                facecolors=COL[rep] if full else "white",
                edgecolors=COL[rep],
                zorder=3,
            )
            plotted.append((sc.get_offsets()[0][0], int(r["bge_tokens"])))
            src.append(
                {
                    k: r[k]
                    for k in (
                        "representation",
                        "unit_handle",
                        "unit_kind",
                        "bge_tokens",
                        "over_limit_by",
                        "n_cases_citing",
                        "strongest_case_scope",
                    )
                }
                | {"y_offset": round(off, 3)}
            )
        t = np.array([int(r["bge_tokens"]) for r in s])
        med = float(np.median(t))
        ax.plot([med, med], [y - 0.42, y + 0.42], color=COL["text"], lw=0.9, zorder=4)
        ax.text(
            3350, y, f"{len(s)} units\nmedian {med:.0f}", va="center", ha="left", fontsize=BASE - 1
        )
    ax.axvline(384, color=COL["text"], lw=0.7, ls=(0, (3, 2)))
    ax.text(388, 1.45, "384-token limit", fontsize=BASE - 1, ha="left", va="bottom")
    ax.set_xscale("log")
    ax.set_xlim(340, 3300)
    ax.set_ylim(-0.65, 1.65)
    ticks = [384, 512, 768, 1024, 1536, 2048, 3072]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_yticks(range(2))
    ax.set_yticklabels([NAME[r] for r in REPS[::-1]])
    ax.set_xlabel("BGE tokens of the excluded unit (context prefix + text, log scale)")
    base.style(ax, "x")
    h = [
        Line2D(
            [],
            [],
            marker=m,
            ls="",
            color=COL["text"],
            mfc=COL["text"],
            ms=4.5,
            label=k.replace("_", " "),
        )
        for k, m in kinds.items()
    ]
    h += [
        Line2D(
            [],
            [],
            marker="o",
            ls="",
            color=COL["text"],
            mfc="white",
            ms=4.5,
            label="open: cited only where route loss\nis not established",
        ),
        Line2D([], [], color=COL["text"], lw=0.9, label="median"),
    ]
    fig.legend(
        handles=h,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.06),
        ncol=5,
        fontsize=BASE - 1.5,
        handletextpad=0.4,
        columnspacing=1.0,
    )
    ck.close(
        "fig2",
        "plotted x equals unit token lengths",
        [a for a, _ in plotted],
        [b for _, b in plotted],
    )
    ck.close("fig2", "all distinct relevant units plotted", len(plotted), len(rows))
    ck.ok(
        "fig2",
        "all units exceed 384 and are inside the axis",
        all(384 < b < 3300 for _, b in plotted),
    )
    save(fig, out, "fig_relevant_excluded_unit_lengths")
    write_csv(out / "source_data/fig_relevant_excluded_unit_lengths.csv", src)


def fig_matched(P, out, ck):
    rows = base.read_csv(P / "tables/matched_cross_table.csv")
    keys = [
        "delivered",
        "failure:index",
        "failure:assembly",
        "failure:not_determined",
        "unresolved",
    ]
    labels = ["Delivered", "Index", "Assembly", "Not\ndetermined", "Unresolved"]
    m = np.zeros((5, 5), int)
    for r in rows:
        m[keys.index(r["JATS"]), keys.index(r["PDF_DOCLING"])] = int(r["items"])
    ck.close("fig3", "matched items sum to 305", m.sum(), 305)
    fig, ax = plt.subplots(figsize=(4.6, 3.5))
    shade = np.log1p(m) / np.log1p(m.max())
    texts = {}
    for i in range(5):
        for j in range(5):
            g = 1 - 0.55 * shade[i, j]
            ax.add_patch(
                Rectangle(
                    (j, i),
                    1,
                    1,
                    facecolor=(g, g, g) if m[i, j] else "white",
                    edgecolor=GRID,
                    linewidth=0.6,
                )
            )
            texts[i, j] = ax.text(
                j + 0.5,
                i + 0.5,
                str(m[i, j]) if m[i, j] else "·",
                ha="center",
                va="center",
                fontsize=BASE,
                color="white" if g < 0.6 else COL["text"],
            )
    ax.add_patch(
        Rectangle(
            (0, 1), 1, 1, fill=False, edgecolor=COL["JATS"], linewidth=1.8, clip_on=False, zorder=4
        )
    )
    ax.add_patch(
        Rectangle(
            (1, 0),
            1,
            1,
            fill=False,
            edgecolor=COL["PDF_DOCLING"],
            linewidth=1.8,
            clip_on=False,
            zorder=4,
        )
    )
    ax.set_xlim(0, 5)
    ax.set_ylim(5, 0)
    ax.set_aspect(0.72)
    ax.set_xticks(np.arange(5) + 0.5)
    ax.set_xticklabels(labels, fontsize=BASE - 1)
    ax.set_yticks(np.arange(5) + 0.5)
    ax.set_yticklabels(labels, fontsize=BASE - 1)
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel(
        "PDF_DOCLING state of the same question", color=COL["PDF_DOCLING"], fontweight="bold"
    )
    ax.set_ylabel("JATS state", color=COL["JATS"], fontweight="bold")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ck.close(
        "fig3",
        "cell labels equal the cross table",
        [int(t.get_text()) if t.get_text() != "·" else 0 for t in texts.values()],
        [m[k] for k in texts],
    )
    save(fig, out, "fig_matched_question_states")
    write_csv(
        out / "source_data/fig_matched_question_states.csv",
        [
            {"JATS": keys[i], "PDF_DOCLING": keys[j], "items": int(m[i, j])}
            for i in range(5)
            for j in range(5)
        ],
    )


CAPTIONS = """Earliest identified failure stage in the original confirmatory campaign (repeat 1). (a) Denominator: all 305 eligible questions per representation; delivered observations are omitted from the bar, and the 26 unresolved Stage B observations (16 JATS, 10 PDF_DOCLING) were not mechanism-reviewed and are neither successes nor mechanism-free. (b) Denominator: confirmed delivery failures (52 JATS, 21 PDF_DOCLING). No case was assigned to canonical, retrieval or rendering-faithfulness as its earliest stage. "Index" means that every sufficient evidence route identified in a targeted search of the full indexed collection lost a required component because a unit over 384 BGE tokens was excluded whole; this is not proof that no other route exists. Diagnoses are an AI-assisted review approved by a single researcher, with incomplete masking; they are descriptive, not causal.

Token lengths of the distinct excluded units that the approved route summaries cite as holding required evidence (each source unit counted once, however many cases cite it), by representation. Marker shape gives the recorded unit kind; filled markers are cited in at least one case where all identified sufficient routes were lost; open markers are cited only in cases with a surviving or uncertain route. The vertical tick is the median; the dashed line is the 384-token limit. Vertical spread within a row only separates overlapping points. Units over the limit that no case cites are not shown; length alone does not establish evidence loss.

Matched-question states for the 305 benchmark questions: cell counts of the JATS state (rows) against the PDF_DOCLING state (columns) of the same question; shading is logarithmic. Outlined cells are questions with an index-stage diagnosis in one representation and delivered evidence in the other (33 for JATS, 0 for PDF_DOCLING). "Unresolved" is an unresolved original Stage B judgment, not reviewed for mechanism. The table describes where diagnoses fall relative to the representation difference; it is not a causal decomposition and does not show that removing the exclusion would recover these questions.
"""


def main(argv=None):
    data = L.EXTENSION_DATA
    p = argparse.ArgumentParser()
    p.add_argument("--mechanism", type=Path, default=data / f"{L.MECHANISM}")
    a = p.parse_args(argv)
    out = a.mechanism / "figures"
    ck = base.Checks()
    for f in (fig_stages, fig_units, fig_matched):
        f(a.mechanism, out, ck)
    (out / "captions.md").write_text(CAPTIONS, encoding="utf-8")
    (out / "validation_log.json").write_text(
        json.dumps(
            {"checks": ck.log, "all_pass": all(c["pass"] for c in ck.log), "n": len(ck.log)},
            indent=1,
        ),
        encoding="utf-8",
    )
    inputs = [
        "tables/eligible_305_partition.csv",
        "units/excluded_units_deduplicated.csv",
        "tables/matched_cross_table.csv",
    ]
    (out / "input_artifact_hashes.json").write_text(
        json.dumps({i: base.sha256(a.mechanism / i) for i in inputs}, indent=1), encoding="utf-8"
    )
    import matplotlib

    (out / "environment.txt").write_text(
        f"python {platform.python_version()}\nmatplotlib {matplotlib.__version__}\nnumpy {np.__version__}\nplatform {platform.platform()}\n",
        encoding="utf-8",
    )
    print(f"{len(ck.log)} checks passed")


if __name__ == "__main__":
    main()
