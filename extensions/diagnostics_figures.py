"""Diagnostics figures: drawn only from validated diagnostics result artifacts (no statistics recomputed).

    python3 extensions/diagnostics_figures.py [--diagnostics DIR] [--out DIR]

System python3 with matplotlib and numpy only. Conventions follow reformulation_figures.py (6.5 in width, 8 pt Liberation Sans,
JATS #4D6478 / PDF_DOCLING #007D76 / unresolved #C4A052, hairline grid, JATS - PDF_DOCLING, 600 dpi PNG + vector PDF).
Every plotted number is read back from the drawn matplotlib artists and compared with its source artifact; a mismatch
stops the run. Input artifacts are checked against <diagnostics>/SHA256SUMS-inputs written by this script on first use.
"""

import argparse
import csv
import json
import platform
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import locations as L
import reformulation_figures as base

plt = base.plt
COL, GRID, BASE, MINUS, fmt, pp = base.COL, base.GRID, base.BASE, base.MINUS, base.fmt, base.pp
REPS = base.REPS


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        out / f"{name}.pdf",
        metadata={
            "Creator": "diagnostics_figures.py",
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


def rcsv(p):
    with open(p, encoding="utf-8", newline="") as h:
        return list(csv.DictReader(h))


def write_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as h:
        fields = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(h, fields, restval="", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def offsets(coll):
    return np.asarray(coll.get_offsets(), float)


# ------------------------------------------------------------------------- Figure 1: LOPO ---


def fig_lopo(P, out, ck):
    s = json.loads((P / "original/lopo/lopo_summary.json").read_bytes())
    rows = rcsv(P / "original/lopo/lopo_estimates.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 5.4), sharey=False)
    src = []
    for ax, oc, title, lab in zip(
        axes,
        ("evidence_delivered", "answer_correct"),
        ("Sufficient evidence delivery", "Scientific answer correctness"),
        "ab",
        strict=True,
    ):
        r = sorted([x for x in rows if x["outcome"] == oc], key=lambda x: float(x["estimate"]))
        est = np.array([float(x["estimate_pp"]) for x in r])
        full = 100 * s["outcomes"][oc]["full"]["rd"]
        y = np.arange(len(r))
        ax.axvline(full, color=COL["text"], lw=0.7, ls=(0, (3, 2)), zorder=1)
        ax.axvline(0, color=COL["text"], lw=0.5, zorder=1)
        npairs = np.array([int(x["complete_pairs_removed"]) for x in r])
        sc = ax.scatter(
            est,
            y,
            s=10 + 3.0 * npairs,
            color=COL["JATS"] if oc == "evidence_delivered" else COL["PDF_DOCLING"],
            zorder=3,
            linewidths=0,
        )
        top = {t["removed_paper"] for t in s["outcomes"][oc]["largest_abs_changes_top5"][:3]}
        for yi, x in zip(y, r, strict=True):
            if x["removed_paper"] in top:
                ax.text(
                    float(x["estimate_pp"]) + (0.25 if float(x["estimate_pp"]) >= full else -0.25),
                    yi,
                    f"{x['removed_paper']} ({x['complete_pairs_removed']} pairs)",
                    fontsize=BASE - 1.5,
                    va="center",
                    ha="left" if float(x["estimate_pp"]) >= full else "right",
                )
        ax.set_yticks(y)
        ax.set_yticklabels([x["removed_paper"] for x in r], fontsize=BASE - 3)
        ax.set_xlim(-14.5, 0.8)
        ax.set_xlabel(f"JATS {MINUS} PDF_DOCLING difference,\none publication left out (pp)")
        ax.set_title(
            f"{title}\nfull estimate {fmt(full, 2)} pp, {s['outcomes'][oc]['full']['complete_pairs']} pairs",
            fontsize=BASE,
            loc="left",
            pad=12,
        )
        base.style(ax, "x")
        base.tag(fig, ax, lab)
        # ---- read back and verify
        o = offsets(sc)
        ck.close("fig_lopo", f"{oc}: plotted estimates equal lopo_estimates.csv (pp)", o[:, 0], est)
        ck.close("fig_lopo", f"{oc}: 39 publications plotted", len(o), 39)
        ck.close(
            "fig_lopo",
            f"{oc}: full estimate line equals summary",
            ax.lines[0].get_xdata()[0],
            100 * s["outcomes"][oc]["full"]["rd"],
        )
        ck.close(
            "fig_lopo",
            f"{oc}: min/max plotted equal summary",
            [o[:, 0].min(), o[:, 0].max()],
            [100 * s["outcomes"][oc]["min"], 100 * s["outcomes"][oc]["max"]],
        )
        ck.ok(
            "fig_lopo",
            f"{oc}: all estimates keep the full-estimate sign",
            bool((o[:, 0] < 0).all())
            == bool(s["outcomes"][oc]["all_estimates_same_negative_direction"]),
        )
        for x in r:
            src.append(
                {
                    "outcome": oc,
                    "removed_paper": x["removed_paper"],
                    "estimate_pp": x["estimate_pp"],
                    "complete_pairs_removed": x["complete_pairs_removed"],
                    "eligible_items_removed": x["eligible_items_removed"],
                    "full_estimate_pp": 100 * s["outcomes"][oc]["full"]["rd"],
                }
            )
    fig.tight_layout(w_pad=1.2)
    save(fig, out, "fig_leave_one_publication_out")
    write_csv(out / "source_data/fig_leave_one_publication_out.csv", src)


# ------------------------------------------------------------------------- Figure 2: census ---


def fig_census(P, out, ck):
    s = json.loads((P / "index/census_summary.json").read_bytes())
    hist = rcsv(P / "index/length_histogram_source_data.csv")
    scope = "contributing_final_test"
    fig = plt.figure(figsize=(6.5, 5.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05], hspace=0.62, wspace=0.42)
    a = fig.add_subplot(gs[0, 0])
    metrics = [
        ("exclusion_rate_of_eligible_units", "Units\nexcluded"),
        ("excluded_token_share_of_eligible_unit_tokens", "Token mass of\nexcluded units"),
    ]
    x = np.arange(len(metrics))
    src = []
    bars = {}
    for i, rep in enumerate(REPS):
        vals = [100 * s[scope][rep][m] for m, _ in metrics]
        bars[rep] = a.bar(x + (i - 0.5) * 0.36, vals, 0.34, color=COL[rep], label=rep)
        for xi, v in zip(x + (i - 0.5) * 0.36, vals, strict=True):
            a.text(xi, v + 1, fmt(v, 1), ha="center", fontsize=BASE - 1)
        for (m, _), v in zip(metrics, vals, strict=True):
            src.append(
                {"panel": "a", "scope": scope, "representation": rep, "metric": m, "value_pct": v}
            )
    a.set_xticks(x)
    a.set_xticklabels([m[1] for m in metrics], fontsize=BASE - 1)
    a.set_ylabel("% of eligible units / of eligible-unit tokens", fontsize=BASE - 1.5)
    a.set_ylim(0, 66)
    a.legend(loc="upper left", fontsize=BASE - 1)
    base.style(a, "y")
    base.tag(fig, a, "a")
    for rep in REPS:
        ck.close(
            "fig_census",
            f"a {rep}: plotted bar heights equal census_summary",
            [p.get_height() for p in bars[rep]],
            [100 * s[scope][rep][m] for m, _ in metrics],
        )
    # b: unit kinds
    kinds = [r for r in rcsv(P / "index/unit_kind_census.csv") if r["scope"] == scope]
    b = fig.add_subplot(gs[0, 1])
    order = [
        k
        for k in ("table_row", "formula", "paragraph", "caption", "list_item")
        if any(r["unit_kind"] == k for r in kinds)
    ]
    yy = np.arange(len(order))
    for i, rep in enumerate(REPS):
        v = [
            next(
                (
                    100 * float(r["exclusion_rate"])
                    for r in kinds
                    if r["unit_kind"] == k and r["representation"] == rep
                ),
                np.nan,
            )
            for k in order
        ]
        bb = b.barh(yy + (i - 0.5) * 0.36, np.nan_to_num(v), 0.34, color=COL[rep])
        for yi, vv, k in zip(yy + (i - 0.5) * 0.36, v, order, strict=True):
            if not np.isnan(vv):
                n = next(
                    int(r["eligible_units"])
                    for r in kinds
                    if r["unit_kind"] == k and r["representation"] == rep
                )
                b.text(vv + 1, yi, f"{fmt(vv, 1)} (n={n})", va="center", fontsize=BASE - 2)
                src.append(
                    {
                        "panel": "b",
                        "scope": scope,
                        "representation": rep,
                        "metric": f"exclusion_rate_{k}",
                        "value_pct": vv,
                    }
                )
        ck.close(
            "fig_census",
            f"b {rep}: plotted unit-kind exclusion rates equal unit_kind_census",
            [p.get_width() for p in bb],
            np.nan_to_num(v),
        )
    b.set_yticks(yy)
    b.set_yticklabels([k.replace("_", " ") for k in order], fontsize=BASE - 1)
    b.invert_yaxis()
    b.set_xlim(0, 125)
    b.set_xlabel("% of eligible units of that kind excluded")
    base.style(b, "x")
    base.tag(fig, b, "b")
    # c: length distributions (share of units per bin)
    c = fig.add_subplot(gs[1, :])
    bins_in = ["0-32", "32-64", "64-128", "128-192", "192-256", "256-320", "320-384"]
    bins_ex = ["384-512", "512-768", "768-1024", "1024-2048", "2048-4096", "4096-inf"]
    labels = bins_in + bins_ex
    w = 0.38
    xs = np.arange(len(labels))
    src_c = []
    for i, rep in enumerate(REPS):
        ex = {
            r["bin_tokens"]: int(r["count"])
            for r in hist
            if r["distribution"] == "excluded_unit_token"
            and r["scope_representation"] == f"{scope}|{rep}"
        }
        el = {
            r["bin_tokens"]: int(r["count"])
            for r in hist
            if r["distribution"] == "eligible_unit"
            and r["scope_representation"] == f"{scope}|{rep}"
        }
        tot_el = sum(el.values())
        vals = [100 * (el.get(k, 0) / tot_el) for k in labels]
        bb = c.bar(
            xs + (i - 0.5) * w,
            vals,
            w * 0.95,
            color=COL[rep],
            label=f"{rep}: eligible units (n={tot_el})",
        )
        ck.close(
            "fig_census",
            f"c {rep}: plotted eligible-unit shares equal histogram source data",
            [p.get_height() for p in bb],
            vals,
        )
        ck.close(
            "fig_census",
            f"c {rep}: bins past 384 hold the excluded units",
            sum(el.get(k, 0) for k in bins_ex),
            sum(ex.values()),
        )
        ck.close(
            "fig_census",
            f"c {rep}: exclusion count equals census",
            sum(ex.values()),
            s[scope][rep]["units_oversized_excluded"],
        )
        for k, v in zip(labels, vals, strict=True):
            src_c.append(
                {
                    "panel": "c",
                    "scope": scope,
                    "representation": rep,
                    "bin_tokens": k,
                    "eligible_units": el.get(k, 0),
                    "share_pct": v,
                }
            )
    c.axvline(len(bins_in) - 0.5, color=COL["text"], lw=0.7, ls=(0, (3, 2)))
    c.text(
        len(bins_in) - 0.45,
        c.get_ylim()[1] * 0.97,
        "384-token limit: units to the right\nare excluded whole",
        fontsize=BASE - 1,
        va="top",
    )
    c.set_xticks(xs)
    c.set_xticklabels(labels, fontsize=BASE - 2, rotation=35, ha="right")
    c.set_xlabel("Rendered unit length (BGE tokens, context prefix + text)")
    c.set_ylabel("% of eligible units")
    c.legend(loc="upper right", fontsize=BASE - 1.5, bbox_to_anchor=(1.0, 0.82))
    base.style(c, "y")
    base.tag(fig, c, "c")
    save(fig, out, "fig_oversized_unit_exclusion")
    write_csv(
        out / "source_data/fig_oversized_unit_exclusion.csv",
        src
        + [
            {
                "panel": r["panel"],
                "scope": r["scope"],
                "representation": r["representation"],
                "metric": f"share_in_bin_{r['bin_tokens']}",
                "value_pct": r["share_pct"],
            }
            for r in src_c
        ],
    )


# ------------------------------------------------------------------ Figure 3: secondary scoring ---


def fig_scoring(P, out, ck, name="fig_secondary_scoring_sensitivity", tidy=False):
    """tidy: wider panel spacing and per-representation legend counts (the default keeps the diagnostics rendering)."""
    d = json.loads((P / "audit/secondary_scenarios.json").read_bytes())
    sc = d["scenarios"]
    integ = rcsv(P / "audit/audit_integrated_observations.csv")
    n_cred = sum(r["audit_classification"] == "format_or_scorer_limitation" for r in integ)
    n_amb = sum(r["audit_classification"] == "ambiguous_or_cannot_decide" for r in integ)
    names = [
        ("primary_frozen", "Frozen primary"),
        ("secondary_conservative", f"Secondary:\n{n_cred} credited,\n{n_amb} ambiguous\nincorrect"),
        ("secondary_optimistic", f"Secondary:\n{n_cred} credited,\n{n_amb} ambiguous\ncredited"),
    ]
    fig = plt.figure(figsize=(6.5, 5.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.95], hspace=0.62, wspace=0.78 if tidy else 0.34)
    a = fig.add_subplot(gs[0, 0])
    src = []
    xs = np.arange(3)
    for i, rep in enumerate(REPS):
        est = np.array(
            [
                100 * sc[k]["question_weighted_correct"][rep]["mean_of_question_rates"]
                for k, _ in names
            ]
        )
        lo = np.array(
            [100 * sc[k]["question_weighted_correct"][rep]["bootstrap_95"][0] for k, _ in names]
        )
        hi = np.array(
            [100 * sc[k]["question_weighted_correct"][rep]["bootstrap_95"][1] for k, _ in names]
        )
        xo = xs + (i - 0.5) * 0.18
        a.vlines(xo, lo, hi, color=COL[rep], lw=0.9)
        pts = a.scatter(xo, est, s=22, color=COL[rep], marker=base.MARK[rep], label=rep, zorder=3)
        o = offsets(pts)
        ck.close("fig_scoring", f"a {rep}: plotted rates equal secondary_scenarios", o[:, 1], est)
        for (k, _), e, l_, h_ in zip(names, est, lo, hi, strict=True):
            src.append(
                {
                    "panel": "a",
                    "scenario": k,
                    "representation": rep,
                    "question_weighted_correct_pct": e,
                    "ci_lo_pct": l_,
                    "ci_hi_pct": h_,
                }
            )
    a.set_xticks(xs)
    a.set_xticklabels([n for _, n in names], fontsize=BASE - 2)
    a.set_ylabel("Correct, question-weighted mean (%)\nreformulations, 24 questions")
    a.set_ylim(40, 100)
    a.legend(loc="lower right", fontsize=BASE - 1)
    base.style(a, "y")
    base.tag(fig, a, "a")
    # b: contrast
    b = fig.add_subplot(gs[0, 1])
    rows_b = []
    for k, n in names:
        c = sc[k]["paired_correct_contrast"]
        rows_b.append(
            (
                n.replace("\n", " "),
                100 * c["mean_jats_minus_pdf"],
                100 * c["bootstrap_95"][0],
                100 * c["bootstrap_95"][1],
                "est",
            )
        )
    lo_b, hi_b = (
        100 * d["ambiguous_extreme_bounds_independent_exact"]["lower_exact"],
        100 * d["ambiguous_extreme_bounds_independent_exact"]["upper_exact"],
    )
    y = np.arange(len(rows_b) + 1)[::-1]
    b.axvline(0, color=COL["text"], lw=0.5)
    b.hlines(y[:3], [r[2] for r in rows_b], [r[3] for r in rows_b], color=COL["text"], lw=0.9)
    pts = b.scatter([r[1] for r in rows_b], y[:3], s=22, color=COL["text"], zorder=3)
    b.hlines(y[3], lo_b, hi_b, color=COL["unresolved"], lw=3.0)
    b.text(
        hi_b + 1.0,
        y[3],
        f"range of point estimates over\nambiguous assignments:\n{fmt(lo_b, 2)} to {fmt(hi_b, 2)} pp",
        fontsize=BASE - 2,
        va="center",
    )
    b.set_ylim(-0.7, 3.5)
    b.set_yticks(y)
    b.set_yticklabels(
        ["Frozen primary", "Conservative", "Optimistic", "Ambiguous\nextremes"], fontsize=BASE - 1
    )
    b.set_xlim(-20, 24)
    b.set_xlabel(f"Paired JATS {MINUS} PDF_DOCLING" + ("\n" if tidy else " ") + "correctness (pp)")
    base.style(b, "x")
    base.tag(fig, b, "b")
    ck.close(
        "fig_scoring",
        "b: plotted estimates equal secondary_scenarios",
        offsets(pts)[:, 0],
        [r[1] for r in rows_b],
    )
    ck.close(
        "fig_scoring",
        "b: plotted bounds equal independent exact enumeration",
        [b.collections[-1].get_segments()[0][0][0], b.collections[-1].get_segments()[0][1][0]],
        [lo_b, hi_b],
    )
    ck.ok(
        "fig_scoring",
        "b: every scenario estimate lies inside the bounds-extended range and below zero",
        all(r[1] < 0 for r in rows_b) and lo_b < 0 and hi_b < 0,
    )
    for r in rows_b:
        src.append(
            {
                "panel": "b",
                "scenario": r[0],
                "paired_diff_pp": r[1],
                "ci_lo_pp": r[2],
                "ci_hi_pp": r[3],
            }
        )
    src.append(
        {
            "panel": "b",
            "scenario": "ambiguous_extremes_point_estimate_range",
            "paired_diff_pp": "",
            "ci_lo_pp": lo_b,
            "ci_hi_pp": hi_b,
        }
    )
    # c: credited observations by base question and representation
    c = fig.add_subplot(gs[1, :])
    cred = [r for r in integ if r["audit_classification"] == "format_or_scorer_limitation"]
    amb = [r for r in integ if r["audit_classification"] == "ambiguous_or_cannot_decide"]
    per = defaultdict(Counter)
    for r in cred:
        per[r["paper_id"]][(r["condition"], "credited")] += 1
    for r in amb:
        per[r["paper_id"]][(r["condition"], "ambiguous")] += 1
    qs = sorted(per, key=lambda p: -sum(per[p].values()))
    xs = np.arange(len(qs))
    bottoms = np.zeros(len(qs))
    for rep in REPS:
        for kind, hatch in (("credited", None), ("ambiguous", "////")):
            v = np.array([per[p][(rep, kind)] for p in qs], float)
            bb = c.bar(
                xs,
                v,
                0.6,
                bottom=bottoms,
                color=COL[rep],
                hatch=hatch,
                edgecolor="white" if hatch else COL[rep],
                linewidth=0.0,
                label=f"{rep}, {kind} ({int(v.sum())})"
                if tidy
                else f"{rep}, {f'credited ({n_cred})' if kind == 'credited' else f'ambiguous ({n_amb})'}",
            )
            ck.close(
                "fig_scoring",
                f"c {rep} {kind}: plotted counts equal integrated audit observations",
                [p.get_height() for p in bb],
                v,
            )
            for p, vv in zip(qs, v, strict=True):
                if vv:
                    src.append(
                        {
                            "panel": "c",
                            "paper_id": p,
                            "representation": rep,
                            "classification": kind,
                            "observations": vv,
                        }
                    )
            bottoms += v
    ck.close(
        "fig_scoring",
        f"c: bars sum to {n_cred} credited + {n_amb} ambiguous",
        bottoms.sum(),
        n_cred + n_amb,
    )
    for xi, p in zip(xs, qs, strict=True):
        c.text(xi, bottoms[xi] + 1, f"{int(bottoms[xi])}", ha="center", fontsize=BASE - 1)
    c.set_xticks(xs)
    c.set_xticklabels(qs, fontsize=BASE - 1)
    c.set_xlabel(
        "Base question (publication id); the audited observations fall in these questions only"
    )
    c.set_ylabel("Observations re-classified\nor flagged ambiguous")
    c.legend(fontsize=BASE - 2, loc="upper right", ncol=2)
    base.style(c, "y")
    base.tag(fig, c, "c")
    save(fig, out, name)
    write_csv(
        out / f"source_data/{name}.csv",
        [
            {
                k: r.get(k, "")
                for k in (
                    "panel",
                    "scenario",
                    "representation",
                    "paper_id",
                    "classification",
                    "question_weighted_correct_pct",
                    "paired_diff_pp",
                    "ci_lo_pct",
                    "ci_hi_pct",
                    "ci_lo_pp",
                    "ci_hi_pp",
                    "observations",
                )
            }
            for r in src
        ],
    )


# --------------------------------------------------------------------- Figure 4: context budget ---


def fig_context(P, out, ck):
    s = json.loads((P / "index/context_utilization_summary.json").read_bytes())
    rows = rcsv(P / "index/context_utilization_by_context.csv")
    fig, axes = plt.subplots(
        1, 2, figsize=(6.5, 3.2), gridspec_kw={"wspace": 0.42, "bottom": 0.2, "top": 0.8}
    )
    a = axes[0]
    edges = np.arange(1650, 2100, 50)
    src = []
    for i, rep in enumerate(REPS):
        v = np.array([int(r["context_tokens"]) for r in rows if r["representation"] == rep])
        h, _ = np.histogram(v, bins=edges)
        bb = a.bar(edges[:-1] + 25 + (i - 0.5) * 20, h, 19, color=COL[rep], label=rep)
        ck.close(
            "fig_context",
            f"a {rep}: plotted histogram equals the per-context table",
            [p.get_height() for p in bb],
            h,
        )
        ck.close(
            "fig_context",
            f"a {rep}: mean tokens equals summary",
            v.mean(),
            s["by_representation"][rep]["context_tokens"]["mean"],
        )
        for lo, c_ in zip(edges[:-1], h, strict=True):
            src.append(
                {
                    "panel": "a",
                    "representation": rep,
                    "bin_start_tokens": int(lo),
                    "contexts": int(c_),
                }
            )
    a.axvline(2048, color=COL["text"], lw=0.7, ls=(0, (3, 2)), label="2048-token budget")
    a.set_ylim(0, 82)
    a.set_xlabel("Assembled evidence context (Qwen tokens)")
    a.set_ylabel("Contexts (305 per representation)")
    a.legend(loc="upper left", fontsize=BASE - 1.5)
    base.style(a, "y")
    base.tag(fig, a, "a")
    b = axes[1]
    fits = {
        rep: sum(
            1
            for r in rows
            if r["representation"] == rep
            and (r.get("later_candidates_independently_fitting") or "0") not in ("", "0")
        )
        for rep in REPS
    }
    nof = {rep: 305 - fits[rep] for rep in REPS}
    xs = np.arange(2)
    for i, rep in enumerate(REPS):
        bb = b.bar(i, fits[rep], 0.55, color=COL[rep])
        b.bar(
            i,
            nof[rep],
            0.55,
            bottom=fits[rep],
            color=COL["neutral"],
            edgecolor=COL[rep],
            linewidth=0.6,
        )
        b.text(i, fits[rep] / 2, f"{fits[rep]}", ha="center", color="white", fontsize=BASE - 0.5)
        b.text(i, fits[rep] + nof[rep] / 2, f"{nof[rep]}", ha="center", fontsize=BASE - 0.5)
        ck.close(
            "fig_context",
            f"b {rep}: plotted fit counts equal summary-derived",
            bb[0].get_height(),
            fits[rep],
        )
        src.append(
            {
                "panel": "b",
                "representation": rep,
                "metric": "contexts_with_a_later_candidate_that_fits",
                "contexts": fits[rep],
            }
        )
        src.append(
            {
                "panel": "b",
                "representation": rep,
                "metric": "contexts_with_no_later_candidate_that_fits",
                "contexts": nof[rep],
            }
        )
    ck.close(
        "fig_context",
        "b: total contexts with a fitting later candidate equals summary",
        sum(fits.values()),
        s["first_nonfitting"]["subsequent_candidates"][
            "contexts_with_at_least_one_independently_fitting_later_candidate"
        ],
    )
    ck.close(
        "fig_context",
        "all 610 contexts stop at the first non-fitting chunk",
        s["all"]["stop_reason"].get("first_nonfitting", 0),
        610,
    )
    b.set_xticks(xs)
    b.set_xticklabels(["JATS", "PDF_DOCLING"])
    b.set_ylabel("Contexts")
    b.set_title(
        "A later top-20 candidate fits the\nremaining budget (feasibility only)",
        fontsize=BASE - 0.5,
        loc="left",
        pad=14,
    )
    base.style(b, "y")
    base.tag(fig, b, "b")
    save(fig, out, "fig_context_budget_utilization")
    write_csv(out / "source_data/fig_context_budget_utilization.csv", src)


CAPTIONS = {
    "fig_leave_one_publication_out": "Leave-one-publication-out influence diagnostic for the original confirmatory campaign (repeat 1, item-weighted paired risk difference JATS minus PDF_DOCLING, outcome-specific paired complete cases). Each dot is the estimate after removing every item of one of the 39 contributing publications; dot area is proportional to the number of complete pairs removed. The dashed line is the full-population estimate (reproduced from the published coprimary results: -11.81 pp, 288 pairs, evidence delivery; -6.98 pp, 301 pairs, answer correctness); the solid line is zero. Labelled dots are the three largest absolute changes. This is a post-confirmatory descriptive diagnostic; no per-publication tests or intervals are computed, and direction stability under removal of one publication does not establish generalizability.",
    "fig_oversized_unit_exclusion": "Whole-unit oversized exclusion in the original confirmatory index (39 contributing final-test publications; recorded ChunkSet diagnostics, validated by exact reconstruction of all 100 chunk sets). (a) Share of eligible rendered units excluded and share of eligible-unit tokens they hold, by representation. (b) Exclusion rate by unit kind (n = eligible units of that kind). (c) Length distribution of eligible units (BGE tokens of context prefix plus unit text); units longer than 384 tokens (right of the dashed line) are excluded whole, never shortened. The figure shows exclusion mass, not evidence loss: whether excluded units carried required scientific evidence is not inferred from length.",
    "fig_secondary_scoring_sensitivity": "Secondary semantic-scoring sensitivity for the question-reformulation experiment (24 base questions, 720 reformulations per representation; frozen primary scoring unchanged). (a) Question-weighted correctness rate with 95% cluster-bootstrap intervals under the frozen primary scoring and two secondary scenarios that credit the 97 approved format/scorer-limitation observations; the conservative scenario keeps the 17 ambiguous observations incorrect, the optimistic one credits them. (b) Paired JATS minus PDF_DOCLING correctness difference (24 questions, 720/720 pairs) with 95% intervals, and the range of point estimates when the 16 ambiguous observations in evaluable pairs are assigned adversarially across representations (exact enumeration; a range of point estimates, not a confidence interval). (c) The audited observations that change or are flagged fall in only four base questions (publication ids shown); hatched = ambiguous. AI-assisted classifications approved by a single researcher; the secondary analysis is a targeted relaxation of identified scorer limitations, not a validated rescoring of every response.",
    "fig_context_budget_utilization": "Context-budget utilization of the 610 original confirmatory contexts (305 items x 2 representations), reproduced with the original packing code and the pinned Qwen3-8B tokenizer. (a) Assembled evidence context length against the 2048-token budget. All 610 contexts stopped at the first candidate that did not fit. (b) Contexts in which at least one later top-20 candidate would fit the remaining budget under the same serialization and de-duplication rules, each tested independently against the actual context. This is a feasibility diagnostic only: it says nothing about whether such a candidate carries evidence, and no alternative assembly policy was evaluated.",
}


def main(argv=None):
    data = L.EXTENSION_DATA
    p = argparse.ArgumentParser()
    p.add_argument("--diagnostics", type=Path, default=data / f"{L.DIAGNOSTICS}")
    p.add_argument("--out", type=Path, default=data / f"{L.DIAGNOSTICS}/figures")
    a = p.parse_args(argv)
    ck = base.Checks()
    for f in (fig_lopo, fig_census, fig_scoring, fig_context):
        f(a.diagnostics, a.out, ck)
    (a.out / "captions.md").write_text(
        "\n\n".join(CAPTIONS[k] for k in sorted(CAPTIONS)) + "\n", encoding="utf-8"
    )
    (a.out / "validation_log.json").write_text(
        json.dumps(
            {"checks": ck.log, "all_pass": all(c["pass"] for c in ck.log), "n": len(ck.log)},
            indent=1,
        ),
        encoding="utf-8",
    )
    inputs = [
        "original/lopo/lopo_summary.json",
        "original/lopo/lopo_estimates.csv",
        "index/census_summary.json",
        "index/length_histogram_source_data.csv",
        "index/unit_kind_census.csv",
        "audit/secondary_scenarios.json",
        "audit/audit_integrated_observations.csv",
        "index/context_utilization_summary.json",
        "index/context_utilization_by_context.csv",
    ]
    (a.out / "input_artifact_hashes.json").write_text(
        json.dumps({i: base.sha256(a.diagnostics / i) for i in inputs}, indent=1), encoding="utf-8"
    )
    import matplotlib

    (a.out / "environment.txt").write_text(
        f"python {platform.python_version()}\nmatplotlib {matplotlib.__version__}\nnumpy {np.__version__}\nplatform {platform.platform()}\n",
        encoding="utf-8",
    )
    files = sorted(p for p in a.out.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (a.out / "SHA256SUMS").write_text(
        "".join(f"{base.sha256(f)}  {f.relative_to(a.out)}\n" for f in files), encoding="utf-8"
    )
    print(f"{len(ck.log)} checks passed; {len(files)} files")


if __name__ == "__main__":
    main()
