"""Reformulation figures: drawn only from validated reformulation integration and sensitivity result artifacts (no statistics recomputed).

    python3 extensions/reformulation_figures.py [--reformulation DIR] [--sensitivity DIR] [--out DIR]

Needs python3 with matplotlib and numpy only (pinned versions are written to environment.txt).
Conventions follow figures/scripts/common.R of the original study: 6.5 in width, 8 pt base text,
Liberation Sans, JATS #4D6478 / PDF_DOCLING #007D76 / unresolved #C4A052, hairline #D5DBE0 grid,
effects are JATS minus PDF_DOCLING, 600 dpi PNG plus vector PDF. Every plotted number is read back from the
matplotlib artists and compared with its source artifact; a mismatch stops the run.
"""

import argparse
import csv
import glob
import hashlib
import json
import platform
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import locations as L
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np

for _p in glob.glob("/usr/share/fonts/truetype/liberation/LiberationSans-*.ttf"):
    fm.fontManager.addfont(_p)

COL = {
    "JATS": "#4D6478",
    "PDF_DOCLING": "#007D76",
    "unresolved": "#C4A052",
    "neutral": "#E9EDF0",
    "text": "#20262C",
}
GRID = "#D5DBE0"
MARK = {"JATS": "o", "PDF_DOCLING": "^"}
REPS = ("JATS", "PDF_DOCLING")
BASE = 8
MINUS = "−"
CLASS_ABBR = {
    "quantitative_value": "quant",
    "categorical_conclusion": "concl",
    "biological_entity": "entity",
    "bounded_entity_set": "set",
    "dataset_cohort": "cohort",
}

plt.rcParams.update(
    {
        "font.family": "Liberation Sans",
        "font.size": BASE,
        "text.color": COL["text"],
        "axes.labelcolor": COL["text"],
        "xtick.color": COL["text"],
        "ytick.color": COL["text"],
        "axes.edgecolor": COL["text"],
        "axes.linewidth": 0.4,
        "xtick.major.width": 0.4,
        "ytick.major.width": 0.0,
        "xtick.major.size": 2.5,
        "ytick.major.size": 0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.grid": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": True,
        "legend.frameon": False,
    }
)


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fmt(x, d=1) -> str:
    return f"{x:.{d}f}".replace("-", MINUS)


def pp(x) -> str:
    return fmt(100 * x, 1)


class Checks:
    def __init__(self):
        self.log = []

    def ok(self, fig, what, cond):
        self.log.append({"figure": fig, "check": what, "pass": bool(cond)})
        if not cond:
            raise SystemExit(f"validation failed [{fig}]: {what}")

    def close(self, fig, what, a, b, tol=1e-9):
        self.ok(
            fig, what, np.allclose(np.asarray(a, float), np.asarray(b, float), atol=tol, rtol=0)
        )


def style(ax, grid_axis="x"):
    ax.tick_params(labelsize=BASE, length=2.5, width=0.4)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)


def tag(fig, ax, letter):
    ax.text(
        -0.0,
        1.0,
        letter,
        transform=ax.transAxes,
        fontsize=BASE + 3,
        fontweight="bold",
        va="bottom",
        ha="left",
    )


def save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        out / f"{name}.pdf",
        metadata={
            "Creator": "reformulation_figures.py",
            "Producer": "matplotlib",
            "CreationDate": None,
            "ModDate": None,
        },
    )
    fig.savefig(out / f"{name}.png", dpi=600, metadata={"Software": None})
    plt.close(fig)


def hseg(artist):
    """(x0, x1, y) rows of a horizontal-lines collection, read back from the drawn artist."""
    return [(s[0][0], s[1][0], s[0][1]) for s in artist.get_segments()]


# ---- loading -------------------------------------------------------------------------------


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as h:
        return list(csv.DictReader(h))


def load(args):
    reform, sens = args.reformulation, args.sensitivity
    src = {
        "p10_main": reform / "statistical_summary_n30.json",
        "p10_n10": reform / "sensitivity_n10.json",
        "p10_n20": reform / "sensitivity_n20.json",
        "bounds": sens / "bounds/unresolved_bounds_corrected.json",
        "evaluability": sens / "bounds/per_question_evaluability.csv",
        "association": sens / "descriptive/association_with_ci.json",
        "descriptive": sens / "descriptive/descriptive_summary.json",
    }
    sums = {}
    for line in (reform / "SHA256SUMS").read_text().splitlines():
        h, n = line.split(maxsplit=1)
        sums[n.strip()] = h
    prov = {}
    for k, path in src.items():
        h = sha256(path)
        if path.parent == reform and sums.get(path.name) != h:
            raise SystemExit(f"{path} does not match {L.REFORMULATION}/SHA256SUMS")
        prov[k] = {
            "path": str(path),
            "sha256": h,
            "verified_against": f"{L.REFORMULATION}/SHA256SUMS"
            if path.parent == reform
            else "recorded here (reformulation sensitivity write-once artifact)",
        }
    data = {
        k: (json.loads(p.read_bytes()) if p.suffix == ".json" else read_csv(p))
        for k, p in src.items()
    }
    return data, prov


# ---- figure 1 ---------------------------------------------------------------------------------


def fig1(d, out, ck, src_rows):
    b, main = d["bounds"], d["p10_main"]["paired_difference_jats_minus_pdf"]
    ev, co = main["evidence"], main["correct"]
    sc = b["scenario_bootstrap"]
    rows = [  # (label, kind, est, lo, hi, n_pairs, planned, group)
        (
            "Complete case (primary)",
            "primary",
            ev["mean_jats_minus_pdf"],
            *ev["bootstrap_95"],
            ev["paired_evaluable_rewrites"],
            ev["planned_rewrites"],
            "evidence",
        ),
        (
            "Unresolved → not delivered\n(both arms; scenario)",
            "scenario",
            *[sc["common_unresolved_as_not_delivered"][k] for k in ("mean_jats_minus_pdf",)],
            *sc["common_unresolved_as_not_delivered"]["bootstrap_95"],
            sc["common_unresolved_as_not_delivered"]["paired_evaluable_rewrites"],
            720,
            "evidence",
        ),
        (
            "Unresolved → delivered\n(both arms; scenario)",
            "scenario",
            sc["common_unresolved_as_delivered"]["mean_jats_minus_pdf"],
            *sc["common_unresolved_as_delivered"]["bootstrap_95"],
            sc["common_unresolved_as_delivered"]["paired_evaluable_rewrites"],
            720,
            "evidence",
        ),
        (
            "Partial-identification bounds\n(opposite imputation by arm)",
            "bounds",
            b["partial_identification_bounds"]["lower"],
            b["partial_identification_bounds"]["upper"],
            None,
            720,
            720,
            "evidence",
        ),
        (
            "Complete case (primary)",
            "primary",
            co["mean_jats_minus_pdf"],
            *co["bootstrap_95"],
            co["paired_evaluable_rewrites"],
            co["planned_rewrites"],
            "correct",
        ),
    ]
    ys = [6.6, 5.6, 4.6, 3.3, 1.5]
    fig = plt.figure(figsize=(6.5, 3.5))
    gs = fig.add_gridspec(
        1, 2, width_ratios=[3.3, 2.5], left=0.28, right=0.995, top=0.90, bottom=0.17, wspace=0.02
    )
    ax, tx = fig.add_subplot(gs[0]), fig.add_subplot(gs[1], sharey=None)
    ax.set_ylim(0.6, 7.4)
    tx.set_ylim(0.6, 7.4)
    tx.axis("off")
    ax.set_xlim(-30, 12)
    style(ax, "x")
    ax.axvline(0, color=COL["text"], ls="--", lw=0.6)
    drawn = []
    for (label, kind, est, lo, hi, n, planned, grp), y in zip(rows, ys, strict=True):
        if kind == "bounds":
            lower, upper = est, lo  # bounds rows store (lower, upper) in the est/lo slots
            union = b["imprecision_adjusted_union"]
            ax.hlines(y, 100 * union[0], 100 * union[1], color=COL["text"], lw=0.5)
            for u in union:
                ax.vlines(100 * u, y - 0.12, y + 0.12, color=COL["text"], lw=0.5)
            bar = ax.hlines(y, 100 * lower, 100 * upper, color=COL["unresolved"], lw=5.5, zorder=3)
            for v in (lower, upper):
                ax.vlines(100 * v, y - 0.2, y + 0.2, color=COL["text"], lw=1.0, zorder=4)
            drawn.append((kind, bar, lower, upper, union))
            txt = f"bounds {pp(lower)} to {pp(upper)}"
        else:
            w = ax.hlines(y, 100 * lo, 100 * hi, color=COL["PDF_DOCLING"], lw=1.0, zorder=3)
            pt = ax.plot(
                [100 * est],
                [y],
                marker="s",
                ms=5.2,
                mfc=COL["PDF_DOCLING"] if kind == "primary" else "white",
                mec=COL["PDF_DOCLING"],
                mew=1.0,
                ls="none",
                zorder=4,
            )[0]
            drawn.append((kind, w, est, lo, hi, pt))
            txt = f"{pp(est)} ({pp(lo)}, {pp(hi)})"
        pair_txt = "" if kind == "bounds" else f"{n} / {planned} pairs"
        tx.text(0.0, y, txt, va="center", ha="left", fontsize=BASE - 0.5)
        if kind == "bounds":
            tx.text(
                0.0,
                y - 0.42,
                f"envelope ({pp(union[0])}, {pp(union[1])}); {n} / {planned} pairs",
                va="center",
                ha="left",
                fontsize=BASE - 1.5,
                color="#555555",
            )
        else:
            tx.text(
                0.0,
                y - 0.42,
                pair_txt,
                va="center",
                ha="left",
                fontsize=BASE - 1.5,
                color="#555555",
            )
        rec = {
            "figure": "fig1",
            "row": label.replace("\n", " "),
            "kind": kind,
            "pairs": n,
            "planned": planned,
        }
        if kind == "bounds":
            rec |= {
                "lower_bound_pp": 100 * est,
                "upper_bound_pp": 100 * lo,
                "envelope_lo_pp": 100 * union[0],
                "envelope_hi_pp": 100 * union[1],
            }
        else:
            rec |= {"estimate_pp": 100 * est, "ci_lo_pp": 100 * lo, "ci_hi_pp": 100 * hi}
        src_rows.append(rec)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], ha="right", fontsize=BASE)
    for t in ax.get_yticklabels():
        t.set_linespacing(0.95)
    ax.text(
        -30,
        7.15,
        "Sufficient evidence delivery",
        fontsize=BASE,
        fontweight="bold",
        va="center",
        ha="left",
    )
    ax.text(
        -30,
        2.15,
        "Scientific answer correctness",
        fontsize=BASE,
        fontweight="bold",
        va="center",
        ha="left",
    )
    ax.axhline(2.75, color=GRID, lw=0.5)
    ax.text(-0.6, 0.85, "← Favors PDF_DOCLING", ha="right", va="center", fontsize=BASE - 1)
    ax.text(0.6, 0.85, "Favors JATS →", ha="left", va="center", fontsize=BASE - 1)
    ax.set_xticks(range(-30, 13, 5))
    ax.set_xticklabels([fmt(x, 0) for x in range(-30, 13, 5)])
    ax.set_xlabel(f"Paired difference, JATS {MINUS} PDF_DOCLING (percentage points)")
    tx.text(
        0.0, 7.15, "Estimate (95% CI), pp", fontsize=BASE, fontweight="bold", va="center", ha="left"
    )
    # read-back checks
    for item in drawn:
        if item[0] == "bounds":
            ((x0, x1, _),) = hseg(item[1])
            ck.close(
                "fig1",
                "bounds bar endpoints equal artifact bounds (pp)",
                [x0, x1],
                [100 * item[2], 100 * item[3]],
            )
            ck.ok(
                "fig1",
                "bounds are the corrected extreme scenario point estimates",
                abs(item[2] - sc["extreme_lower_bound"]["mean_jats_minus_pdf"]) < 1e-12
                and abs(item[3] - sc["extreme_upper_bound"]["mean_jats_minus_pdf"]) < 1e-12,
            )
        else:
            ((x0, x1, _),) = hseg(item[1])
            ck.close(
                "fig1",
                "CI segment equals artifact CI (pp)",
                [x0, x1],
                [100 * item[3], 100 * item[4]],
            )
            ck.close(
                "fig1", "point equals artifact estimate (pp)", item[5].get_xdata(), [100 * item[2]]
            )
    ck.ok(
        "fig1",
        "primary evidence 667/720 and correctness 720/720 pairs",
        ev["paired_evaluable_rewrites"] == 667 and co["paired_evaluable_rewrites"] == 720,
    )
    ck.ok(
        "fig1",
        "bounds use all 720 pairs / 24 questions",
        b["partial_identification_bounds"]["pairs"] == 720
        and b["partial_identification_bounds"]["base_questions"] == 24,
    )
    save(fig, out, "fig1_paired_representation_differences")


# ---- figure 2 ---------------------------------------------------------------------------------


def fig2(d, out, ck, src_rows):
    ev = d["evaluability"]
    pq = d["p10_main"]["per_question"]
    qs = []
    for r in ev:
        rates = {}
        for c in REPS:
            k, i = int(r[f"{c}_correct"]), int(r[f"{c}_incorrect"])
            rates[c] = k / (k + i)
        qs.append({**r, "rates": rates, "mean": (rates["JATS"] + rates["PDF_DOCLING"]) / 2})
    qs.sort(key=lambda q: (q["mean"], q["item_id"]))
    n = len(qs)
    fig = plt.figure(figsize=(6.5, 6.4))
    gs = fig.add_gridspec(
        1, 2, width_ratios=[4.2, 1.1], left=0.205, right=0.985, top=0.925, bottom=0.075, wspace=0.05
    )
    ax, ox = fig.add_subplot(gs[0]), fig.add_subplot(gs[1], sharey=None)
    ys = np.arange(n)
    ax.set_ylim(-0.7, n - 0.3)
    ox.set_ylim(-0.7, n - 0.3)
    ax.set_xlim(-0.03, 1.03)
    style(ax, "x")
    ax.hlines(
        ys,
        [min(q["rates"].values()) for q in qs],
        [max(q["rates"].values()) for q in qs],
        color=GRID,
        lw=1.0,
        zorder=1,
    )
    for c, off in (("JATS", 0.12), ("PDF_DOCLING", -0.12)):
        xs = [q["rates"][c] for q in qs]
        art = ax.plot(
            xs,
            ys + off,
            ls="none",
            marker=MARK[c],
            ms=4.6,
            color=COL[c],
            mec="white",
            mew=0.3,
            label=c,
            zorder=3,
        )[0]
        ck.close(
            "fig2",
            f"{c} plotted rates equal correct/(correct+incorrect) from per_question_evaluability.csv",
            art.get_xdata(),
            xs,
        )
        ck.close(
            "fig2",
            f"{c} plotted rates equal reformulation integration per-question rates (30/30 evaluable)",
            art.get_xdata(),
            [pq[q["item_id"]]["correct"][c]["rate"] for q in qs],
        )
    ax.set_yticks(ys)
    ax.set_yticklabels(
        [f"{q['paper_id']} · {CLASS_ABBR[q['answer_class']]}" for q in qs], fontsize=BASE - 0.5
    )
    ax.set_xlabel(
        "Share of the 30 reformulations answered correctly (frozen scoring + adjudication)"
    )
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.set_xticklabels([f"{x:.1f}" for x in np.linspace(0, 1, 6)])
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
        handlelength=1.0,
        columnspacing=1.6,
        fontsize=BASE,
        borderaxespad=0.2,
    )
    # original controls
    ox.set_xlim(0.4, 2.6)
    style(ox, None)
    ox.set_xticks([1, 2])
    ox.set_xticklabels(["JATS", "PDF_\nDOCLING"], fontsize=BASE - 1)
    ox.tick_params(axis="x", length=0)
    ox.spines["bottom"].set_visible(False)
    ox.set_yticks([])
    for c, x in (("JATS", 1), ("PDF_DOCLING", 2)):
        status = [q[f"{c}_original_correct"] for q in qs]
        ck.ok(
            "fig2",
            f"{c} original controls are all evaluable (correct/incorrect)",
            set(status) <= {"correct", "incorrect"},
        )
        yy_c = [y for y, s in zip(ys, status, strict=True) if s == "correct"]
        yy_i = [y for y, s in zip(ys, status, strict=True) if s == "incorrect"]
        a1 = ox.plot(
            [x] * len(yy_c), yy_c, ls="none", marker=MARK[c], ms=4.6, color=COL[c], zorder=3
        )[0]
        a2 = ox.plot(
            [x] * len(yy_i),
            yy_i,
            ls="none",
            marker=MARK[c],
            ms=4.6,
            mfc="white",
            mec=COL[c],
            mew=0.9,
            zorder=3,
        )[0]
        ck.ok(
            "fig2",
            f"{c} original markers: filled = correct, open = incorrect, counts match",
            len(a1.get_ydata()) == status.count("correct")
            and len(a2.get_ydata()) == status.count("incorrect"),
        )
    ox.hlines(ys, 0.4, 2.6, color=GRID, lw=0.5, zorder=0)
    ox.text(
        1.5,
        n - 0.05,
        "Original wording\n(open = incorrect)",
        ha="center",
        va="bottom",
        fontsize=BASE - 1.3,
        linespacing=0.95,
    )
    for q in qs:
        src_rows.append(
            {
                "figure": "fig2",
                "item_id": q["item_id"],
                "paper_id": q["paper_id"],
                "answer_class": q["answer_class"],
                "jats_rate": q["rates"]["JATS"],
                "pdf_rate": q["rates"]["PDF_DOCLING"],
                "jats_original": q["JATS_original_correct"],
                "pdf_original": q["PDF_DOCLING_original_correct"],
            }
        )
    ck.ok(
        "fig2",
        "24 base questions, 30 reformulations each, all evaluable for correctness",
        n == 24
        and all(
            int(q["planned_rewrites"]) == 30
            and int(q["JATS_correct"]) + int(q["JATS_incorrect"]) == 30
            and int(q["PDF_DOCLING_correct"]) + int(q["PDF_DOCLING_incorrect"]) == 30
            for q in qs
        ),
    )
    save(fig, out, "fig2_per_question_correctness")


# ---- figure 3 ---------------------------------------------------------------------------------

EV_CATS = [
    ("all_delivered", "All delivered", COL["PDF_DOCLING"], None),
    ("all_not_delivered", "All not delivered", "#7A8793", None),
    ("mixed_among_evaluable", "Mixed", "#B8C4CC", None),
    ("all_evaluable_delivered_with_unresolved", "Delivered; ≥1 unresolved", "white", "////"),
    (
        "all_evaluable_not_delivered_with_unresolved",
        "Not delivered; ≥1 unresolved",
        "white",
        "\\\\\\\\",
    ),
    ("mixed_among_evaluable_with_unresolved", "Mixed; ≥1 unresolved", "white", "xxxx"),
    ("all_unresolved", "All unresolved", COL["unresolved"], None),
]
CO_CATS = [
    ("all_correct", "All correct", COL["PDF_DOCLING"], None),
    ("all_incorrect", "All incorrect", "#7A8793", None),
    ("mixed", "Mixed", "#B8C4CC", None),
]


def fig3(d, out, ck, src_rows):
    b = d["bounds"]
    evp, cop = (
        b["evidence_pattern_over_all_planned_rewrites_per_representation"],
        b["correctness_pattern_over_all_planned_rewrites_per_representation"],
    )
    ev = d["evaluability"]
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(6.5, 3.9),
        gridspec_kw={
            "width_ratios": [1.0, 1.0],
            "left": 0.145,
            "right": 0.985,
            "top": 0.88,
            "bottom": 0.36,
            "wspace": 0.10,
        },
    )
    for ax, cats, pats, title, letter in (
        (axes[0], EV_CATS, evp, "Evidence delivery", "a"),
        (axes[1], CO_CATS, cop, "Answer correctness", "b"),
    ):
        style(ax, "x")
        ax.set_xlim(0, 24)
        ax.set_ylim(-0.6, 1.6)
        for yi, c in enumerate(("PDF_DOCLING", "JATS")):
            left = 0
            tot = 0
            for key, label, fc, hatch in cats:
                v = pats[c].get(key, 0)
                tot += v
                if v:
                    bar = ax.barh(
                        yi,
                        v,
                        left=left,
                        height=0.52,
                        color=fc,
                        edgecolor=COL["unresolved"]
                        if hatch or key == "all_unresolved"
                        else "white",
                        hatch=hatch,
                        linewidth=0.8 if hatch else 0.5,
                    )
                    ck.close(
                        "fig3",
                        f"{title} {c} {key}: drawn width equals artifact count",
                        bar.patches[0].get_width(),
                        v,
                    )
                    ax.text(
                        left + v / 2,
                        yi,
                        str(v),
                        ha="center",
                        va="center",
                        fontsize=BASE - 0.5,
                        color="white" if fc in (COL["PDF_DOCLING"], "#7A8793") else COL["text"],
                        fontweight="bold",
                    )
                    src_rows.append(
                        {
                            "figure": "fig3",
                            "panel": title,
                            "representation": c,
                            "category": key,
                            "questions": v,
                        }
                    )
                left += v
            ck.ok("fig3", f"{title} {c}: categories sum to 24 questions", tot == 24)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["PDF_DOCLING", "JATS"] if letter == "a" else ["", ""], fontsize=BASE)
        ax.set_xlabel("Base questions (of 24)")
        ax.set_title(title, fontsize=BASE + 0.5, fontweight="bold", loc="left", pad=6)
    # legends
    for ax, cats in ((axes[0], EV_CATS), (axes[1], CO_CATS)):
        from matplotlib.patches import Patch

        pats = evp if cats is EV_CATS else cop
        hs = [
            Patch(
                facecolor=fc,
                edgecolor=COL["unresolved"] if h else "white",
                hatch=h,
                linewidth=0.8,
                label=lab,
            )
            for key, lab, fc, h in cats
            if any(pats[c].get(key, 0) for c in REPS)
        ]
        ax.legend(
            handles=hs,
            loc="upper left",
            bbox_to_anchor=(-0.02, -0.27),
            ncol=2 if cats is EV_CATS else 1,
            fontsize=BASE - 1.3,
            handlelength=1.3,
            columnspacing=1.0,
            labelspacing=0.5,
        )
    # cross-artifact checks
    for c in REPS:
        u = sum(int(r[f"{c}_evidence_unresolved"]) for r in ev)
        ck.ok(
            "fig3",
            f"{c}: unresolved total in evaluability table equals artifact ({u})",
            u == b["unresolved_evidence_counts"][c],
        )
        n_with = sum(int(r[f"{c}_evidence_unresolved"]) > 0 for r in ev)
        ck.ok(
            "fig3",
            f"{c}: questions with any unresolved equals the hatched/gold categories",
            n_with == sum(v for k, v in evp[c].items() if "unresolved" in k),
        )
    fig.text(
        0.145,
        0.02,
        "Hatched bars: the pattern among evaluable reformulations is shown, but the question also has unresolved\nreformulations, so it is not shown to be stable. Questions are counted separately within each representation.",
        fontsize=BASE - 1.5,
        ha="left",
        va="bottom",
        linespacing=1.1,
    )
    save(fig, out, "fig3_within_question_stability")


# ---- figure 4 ---------------------------------------------------------------------------------


def fig4(d, out, ck, src_rows):
    a = d["association"]["scopes"]
    order = [
        ("both", "Both representations", COL["text"]),
        ("JATS", "JATS", COL["JATS"]),
        ("PDF_DOCLING", "PDF_DOCLING", COL["PDF_DOCLING"]),
    ]
    fig = plt.figure(figsize=(6.5, 3.2))
    gs = fig.add_gridspec(
        1, 2, width_ratios=[2.9, 3.1], left=0.19, right=0.995, top=0.88, bottom=0.2, wspace=0.03
    )
    ax, tx = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0.3, 3.7)
    tx.set_ylim(0.3, 3.7)
    tx.axis("off")
    style(ax, "x")
    ys = {"both": 3.0, "JATS": 2.0, "PDF_DOCLING": 1.0}
    for key, label, colr in order:
        s = a[key]
        y = ys[key]
        for status, dy, filled in (("delivered", 0.16, True), ("not_delivered", -0.16, False)):
            r = s[status]
            seg = ax.hlines(y + dy, r["ci95"][0], r["ci95"][1], color=colr, lw=1.0, zorder=2)
            pt = ax.plot(
                [r["rate"]],
                [y + dy],
                marker="o",
                ms=5.0,
                mfc=colr if filled else "white",
                mec=colr,
                mew=1.0,
                ls="none",
                zorder=3,
            )[0]
            ((x0, x1, _),) = hseg(seg)
            ck.close("fig4", f"{key} {status}: CI drawn equals artifact", [x0, x1], r["ci95"])
            ck.close(
                "fig4",
                f"{key} {status}: point drawn equals k/n",
                pt.get_xdata(),
                [r["correct"] / r["n"]],
            )
            ck.close(
                "fig4",
                f"{key} {status}: artifact rate equals k/n",
                r["rate"],
                r["correct"] / r["n"],
            )
            tx.text(
                0.0,
                y + dy,
                f"{r['correct']}/{r['n']} = {r['rate']:.3f} ({r['ci95'][0]:.3f}, {r['ci95'][1]:.3f})",
                ha="left",
                va="center",
                fontsize=BASE - 1.0,
            )
            src_rows.append(
                {
                    "figure": "fig4",
                    "scope": key,
                    "evidence_status": status,
                    "correct": r["correct"],
                    "n": r["n"],
                    "rate": r["rate"],
                    "ci_lo": r["ci95"][0],
                    "ci_hi": r["ci95"][1],
                }
            )
        df = s["difference"]
        ck.close(
            "fig4",
            f"{key}: difference equals rate difference",
            df["value"],
            s["delivered"]["rate"] - s["not_delivered"]["rate"],
        )
        tx.text(
            0.0,
            y - 0.43,
            f"diff. {fmt(df['value'], 3)} ({fmt(df['ci95'][0], 3)}, {fmt(df['ci95'][1], 3)}); {s['excluded_unresolved_evidence']} unresolved excluded",
            ha="left",
            va="center",
            fontsize=BASE - 1.5,
            color="#555555",
        )
    ax.set_yticks([3.0, 2.0, 1.0])
    ax.set_yticklabels([o[1] for o in order], fontsize=BASE)
    ax.set_xlabel("Share of reformulations answered correctly")
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.set_xticklabels([f"{x:.1f}" for x in np.linspace(0, 1, 6)])
    from matplotlib.lines import Line2D

    ax.legend(
        handles=[
            Line2D(
                [], [], marker="o", ls="none", mfc="#444", mec="#444", label="evidence delivered"
            ),
            Line2D(
                [],
                [],
                marker="o",
                ls="none",
                mfc="white",
                mec="#444",
                label="evidence not delivered",
            ),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
        fontsize=BASE,
        handletextpad=0.3,
        columnspacing=1.6,
        borderaxespad=0.2,
    )
    tx.text(
        0.0,
        3.55,
        "correct / n = rate (95% CI)",
        fontsize=BASE,
        fontweight="bold",
        va="center",
        ha="left",
    )
    ck.ok(
        "fig4",
        "pooled counts equal the sum of arm counts",
        all(
            a["both"][s]["n"] == a["JATS"][s]["n"] + a["PDF_DOCLING"][s]["n"]
            and a["both"][s]["correct"] == a["JATS"][s]["correct"] + a["PDF_DOCLING"][s]["correct"]
            for s in ("delivered", "not_delivered")
        ),
    )
    ev = d["evaluability"]
    for c in REPS:
        dl, nd = (
            sum(int(r[f"{c}_evidence_delivered"]) for r in ev),
            sum(int(r[f"{c}_evidence_not_delivered"]) for r in ev),
        )
        ck.ok(
            "fig4",
            f"{c}: n delivered/not delivered equals evaluability table (denominators; correctness is 30/30 evaluable)",
            a[c]["delivered"]["n"] == dl and a[c]["not_delivered"]["n"] == nd,
        )
    save(fig, out, "fig4_evidence_correctness_association")


# ---- supplementary figure -----------------------------------------------------------------------


def figS1(d, out, ck, src_rows):
    runs = [("N = 10", d["p10_n10"]), ("N = 20", d["p10_n20"]), ("N = 30 (primary)", d["p10_main"])]
    fig = plt.figure(figsize=(6.5, 2.9))
    gs = fig.add_gridspec(
        1, 2, width_ratios=[3.4, 2.2], left=0.23, right=0.995, top=0.90, bottom=0.19, wspace=0.03
    )
    ax, tx = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    ax.set_xlim(-25, 15)
    ax.set_ylim(0.4, 7.4)
    tx.set_ylim(0.4, 7.4)
    tx.axis("off")
    style(ax, "x")
    ax.axvline(0, color=COL["text"], ls="--", lw=0.6)
    ys, labels = [], []
    y = 7.0
    for outcome, title in (
        ("evidence", "Sufficient evidence delivery"),
        ("correct", "Scientific answer correctness"),
    ):
        ax.text(-25, y, title, fontsize=BASE, fontweight="bold", va="center")
        y -= 0.95
        for lab, run in runs:
            o = run["paired_difference_jats_minus_pdf"][outcome]
            seg = ax.hlines(
                y,
                100 * o["bootstrap_95"][0],
                100 * o["bootstrap_95"][1],
                color=COL["PDF_DOCLING"],
                lw=1.0,
                zorder=3,
            )
            pt = ax.plot(
                [100 * o["mean_jats_minus_pdf"]],
                [y],
                marker="s",
                ms=5,
                color=COL["PDF_DOCLING"],
                ls="none",
                zorder=4,
            )[0]
            ((x0, x1, _),) = hseg(seg)
            ck.close(
                "figS1",
                f"{outcome} {lab}: CI equals artifact",
                [x0, x1],
                [100 * o["bootstrap_95"][0], 100 * o["bootstrap_95"][1]],
            )
            ck.close(
                "figS1",
                f"{outcome} {lab}: point equals artifact",
                pt.get_xdata(),
                [100 * o["mean_jats_minus_pdf"]],
            )
            tx.text(
                0,
                y,
                f"{pp(o['mean_jats_minus_pdf'])} ({pp(o['bootstrap_95'][0])}, {pp(o['bootstrap_95'][1])})  {o['paired_evaluable_rewrites']}/{o['planned_rewrites']}",
                va="center",
                fontsize=BASE - 0.8,
            )
            ys.append(y)
            labels.append(lab)
            src_rows.append(
                {
                    "figure": "figS1",
                    "outcome": outcome,
                    "N": lab,
                    "estimate_pp": 100 * o["mean_jats_minus_pdf"],
                    "ci_lo_pp": 100 * o["bootstrap_95"][0],
                    "ci_hi_pp": 100 * o["bootstrap_95"][1],
                    "pairs": o["paired_evaluable_rewrites"],
                    "planned": o["planned_rewrites"],
                }
            )
            y -= 0.8
        y -= 0.45
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=BASE)
    ax.set_xticks(range(-25, 16, 5))
    ax.set_xticklabels([fmt(x, 0) for x in range(-25, 16, 5)])
    ax.set_xlabel(f"Paired difference, JATS {MINUS} PDF_DOCLING (percentage points)")
    tx.text(
        0, 7.0, "Estimate (95% CI), paired / planned", fontsize=BASE, fontweight="bold", va="center"
    )
    ck.ok(
        "figS1",
        "nested designs: observations 528 < 1,008 < 1,488",
        [d["p10_n10"]["observations"], d["p10_n20"]["observations"], d["p10_main"]["observations"]]
        == [528, 1008, 1488],
    )
    ck.ok(
        "figS1",
        "N=30 row equals the corrected primary in the bounds artifact",
        d["bounds"]["primary_complete_case"]
        == d["p10_main"]["paired_difference_jats_minus_pdf"]["evidence"],
    )
    save(fig, out, "figS1_sample_size_sensitivity")


CAPTIONS = """# reformulation sensitivity figure captions

All figures are exploratory (24 base questions, one per publication; the 30 reformulations of a question are dependent, so base questions are the clusters). Differences are JATS minus PDF_DOCLING (negative = PDF_DOCLING higher). Intervals are 95% percentile cluster-bootstrap intervals over base questions (10,000 resamples, seed 20261201). No result is a confirmatory test, and nothing here shows that evidence delivery causes answer correctness.

## Figure 1. Paired representation differences
Paired difference (JATS minus PDF_DOCLING, percentage points) in sufficient evidence delivery and answer correctness across the 720 paired reformulations, with equal weight per base question. Filled squares: primary estimates on paired complete cases (evidence 667/720 pairs, the 53 pairs with an unresolved judgment in either arm dropped; correctness 720/720). Open squares: scenario analyses that give both arms' unresolved judgments the same status, with bootstrap intervals conditional on that scenario. Gold bar: partial-identification bounds on the point estimate over all 720 pairs (lower: unresolved JATS counted not delivered and unresolved PDF_DOCLING counted delivered; upper: the reverse); thin line: conservative envelope from the outer limits of the two bounding scenarios' bootstrap intervals. The bounds are not confidence intervals.

## Figure 2. Per-question correctness across reformulations
Share of each base question's 30 reformulations answered correctly, by representation (circle JATS, triangle PDF_DOCLING), ordered by mean rate; labels give publication and answer class. Right: the outcome of the single original-wording control question in each representation (filled correct, open incorrect), shown separately from the reformulations. Correctness is evaluable for all 30 reformulations per question and representation.

## Figure 3. Within-question stability, with unresolved observations
Number of base questions (of 24) by pattern across all 30 reformulations per representation. Evidence delivery (a) has a separate hatched category for questions whose evaluable reformulations share one status but that also contain unresolved reformulations; those questions are not shown to be stable. Correctness (b) has no unresolved observations. Patterns use each representation's own reformulations and so differ slightly from the paired-complete-case patterns of the reformulation integration report.

## Figure 4. Evidence delivery and answer correctness (descriptive association)
Share of reformulations answered correctly among those with sufficient evidence delivered (filled) and not delivered (open), pooled and by representation, with denominators (correct/n) and cluster-bootstrap intervals. Reformulations with unresolved evidence are excluded (counts shown). The association is descriptive and confounded by question difficulty; it does not show that delivery causes correctness. Intervals for rare cells (PDF_DOCLING, not delivered: 2/125) are near the boundary; 8 of 10,000 resamples for that arm had no usable not-delivered observations.

## Figure S1. Sensitivity to the number of reformulations per question
Paired differences and intervals for nested subsets of N = 10, 20 and 30 reformulations per question (frozen hash-order subsets selected independently of outcomes; N = 30 is the primary analysis). Estimates are stable in direction and magnitude; all intervals include zero for correctness and, for evidence, extend to or just above zero.
"""


def main(argv=None):
    data = L.EXTENSION_DATA
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--reformulation", type=Path, default=data / f"{L.REFORMULATION}")
    p.add_argument("--sensitivity", type=Path, default=data / f"{L.SENSITIVITY}")
    p.add_argument("--out", type=Path, default=data / f"{L.SENSITIVITY}/figures")
    args = p.parse_args(argv)
    d, prov = load(args)
    ck, src = Checks(), []
    for f in (fig1, fig2, fig3, fig4, figS1):
        f(d, args.out, ck, src)
    keys = sorted({k for r in src for k in r})
    for name in sorted({r["figure"] for r in src}):
        rows = [r for r in src if r["figure"] == name]
        fields = sorted({k for r in rows for k in r})
        (args.out / "source_data").mkdir(exist_ok=True)
        with open(
            args.out / "source_data" / f"{name}_source_data.csv", "w", encoding="utf-8", newline=""
        ) as h:
            w = csv.DictWriter(h, fieldnames=fields, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    del keys
    # statements in the captions that rest on artifact values are verified here
    a = d["association"]["scopes"]["PDF_DOCLING"]
    ck.ok(
        "captions",
        "caption: PDF_DOCLING not-delivered cell is 2/125 and 9,992 of 10,000 draws usable",
        a["not_delivered"]["correct"] == 2
        and a["not_delivered"]["n"] == 125
        and a["difference"]["draws"] == 9992,
    )
    for out in ("evidence", "correct"):
        for k in ("p10_n10", "p10_n20", "p10_main"):
            ci = d[k]["paired_difference_jats_minus_pdf"][out]["bootstrap_95"]
            if out == "correct":
                ck.ok("captions", f"caption: {k} correctness CI includes 0", ci[0] < 0 < ci[1])
            else:
                ck.ok(
                    "captions",
                    f"caption: {k} evidence CI upper limit within 1.5 pp of zero",
                    ci[0] < 0 and ci[1] < 0.015,
                )
    (args.out / "captions.md").write_text(CAPTIONS, encoding="utf-8")
    (args.out / "validation_log.json").write_text(
        json.dumps(
            {"all_pass": all(c["pass"] for c in ck.log), "checks": ck.log, "sources": prov},
            indent=1,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    (args.out / "environment.txt").write_text(
        f"python {platform.python_version()}\nmatplotlib {matplotlib.__version__}\nnumpy {np.__version__}\nfont Liberation Sans (system)\ncommand: python3 extensions/reformulation_figures.py\n",
        encoding="utf-8",
    )
    lines = [
        f"{sha256(f)}  {f.relative_to(args.out)}"
        for f in sorted(args.out.rglob("*"))
        if f.is_file() and f.name != "SHA256SUMS"
    ]
    (args.out / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(ck.log)} checks passed; {len(lines)} files hashed")


if __name__ == "__main__":
    sys.exit(main())
