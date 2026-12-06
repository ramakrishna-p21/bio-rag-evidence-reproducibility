"""Deferred-arm answer-correctness figures, drawn only from statistics.json (system python3, matplotlib).

/usr/bin/python3 extensions/deferred_correctness_figures.py --stats DIR --out DIR [--scenario NAME]
"""

import argparse
import json
import platform
from pathlib import Path

import diagnostics_figures as diag
import matplotlib
import numpy as np
import reformulation_figures as base
from reformulation_figures import COL, MARK, REPS, pp

plt = base.plt
ARMS = ("confirmatory", "dense_robustness", "chunk_robustness", "scope_robustness")
LABEL = {
    "confirmatory": "Confirmatory",
    "dense_robustness": "Dense BGE",
    "chunk_robustness": "BM25, 192-token",
    "scope_robustness": "Full-corpus BM25",
    "closed_book": "Closed book",
}
REPNAME = {"JATS": "JATS", "PDF_DOCLING": "PDF_DOCLING"}


def find(rows, **want):
    hit = [r for r in rows if all(r[k] == v for k, v in want.items())]
    assert len(hit) == 1, want
    return hit[0]


def point(ax, ck, name, r, y, colour, marker, scale=100):
    est, lo, hi = (scale * r[k] for k in ("estimate", "ci_low", "ci_high"))
    seg = ax.hlines(y, lo, hi, color=colour, linewidth=1.2)
    dot = ax.plot([est], [y], marker=marker, color=colour, markersize=5, linestyle="none")[0]
    ck.close(name, f"drawn interval y={y}", base.hseg(seg)[0][:2], (lo, hi))
    ck.close(name, f"drawn estimate y={y}", dot.get_xdata(), [est])


def fig_rates(s, out, ck, src):
    name = "fig_correctness_by_configuration"
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    fig.subplots_adjust(left=0.2, right=0.97, top=0.86, bottom=0.15)
    rows, ticks = [], []
    for i, arm in enumerate((*ARMS, "closed_book")):
        y = -i
        ticks.append((y, LABEL[arm]))
        for rep, dy in (
            (("", 0),) if arm == "closed_book" else (("JATS", 0.16), ("PDF_DOCLING", -0.16))
        ):
            r = find(s["rates"], arm=arm, representation=rep)
            colour = COL[rep] if rep else COL["text"]
            point(ax, ck, name, r, y + dy, colour, MARK.get(rep, "s"))
            ax.annotate(
                f"{r['correct']}/{r['correct'] + r['incorrect']}",
                (100 * r["ci_high"], y + dy),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                fontsize=base.BASE - 1.5,
                color=colour,
            )
            rows.append(
                {
                    "configuration": LABEL[arm],
                    "representation": rep or "none",
                    **{
                        k: r[k]
                        for k in (
                            "planned",
                            "correct",
                            "incorrect",
                            "unresolved",
                            "estimate",
                            "ci_low",
                            "ci_high",
                            "publication_weighted",
                            "pw_ci_low",
                            "pw_ci_high",
                        )
                    },
                }
            )
    ax.set_yticks([t[0] for t in ticks], [t[1] for t in ticks])
    ax.set_xlim(0, 95)
    ax.set_xlabel("Correct, % of evaluable questions (repeat 1)")
    ax.axhline(-3.5, color=base.GRID, linewidth=0.8)
    handles = [
        plt.Line2D([], [], color=COL[r], marker=MARK[r], linestyle="none", label=REPNAME[r])
        for r in REPS
    ]
    ax.legend(
        handles=handles, loc="lower left", bbox_to_anchor=(0, 1.0), ncols=2, fontsize=base.BASE
    )
    base.style(ax)
    base.save(fig, out, name)
    diag.write_csv(src / f"{name}.csv", rows)
    return name


def fig_contrasts(s, out, ck, src):
    name = "fig_representation_contrasts"
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.5), gridspec_kw={"width_ratios": [1, 1]})
    fig.subplots_adjust(left=0.18, right=0.97, top=0.82, bottom=0.2, wspace=0.12)
    rows = []
    for ax, key, arms, label in (
        (axes[0], "representation_contrasts", ARMS, "JATS − PDF_DOCLING (pp)"),
        (axes[1], "change_in_representation_contrast", ARMS[1:], "Change from confirmatory (pp)"),
    ):
        for i, arm in enumerate(ARMS):
            if arm not in arms:
                continue
            r = find(s[key], arm=arm)
            point(ax, ck, name, r, -i, COL["text"], "o")
            ax.annotate(
                f"{pp(r['estimate'])}  (n={r['complete']})",
                (100 * r["estimate"], -i),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                fontsize=base.BASE - 1.5,
            )
            rows.append(
                {
                    "panel": key,
                    "configuration": LABEL[arm],
                    **{
                        k: r[k]
                        for k in (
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
                    },
                }
            )
        ax.axvline(0, color=COL["text"], linewidth=0.6, linestyle=(0, (3, 3)))
        ax.set_xlim(-19, 9)
        ax.set_ylim(-3.6, 0.6)
        ax.set_xlabel(label)
        base.style(ax)
    axes[0].set_yticks([-i for i in range(4)], [LABEL[a] for a in ARMS])
    axes[1].set_yticks([-i for i in range(4)], [""] * 4)
    axes[1].text(
        0,
        0,
        "reference",
        ha="center",
        va="center",
        fontsize=base.BASE - 1,
        color=COL["text"],
        bbox={"facecolor": "white", "edgecolor": "none"},
    )
    for ax, letter in zip(axes, "ab"):
        base.tag(fig, ax, letter)
    base.save(fig, out, name)
    diag.write_csv(src / f"{name}.csv", rows)
    return name


def counts(s, arm, rep):
    t = {
        (r["confirmatory"], r["arm_state"]): r["items"]
        for r in s["transitions"]
        if r["arm"] == arm and r["representation"] == rep
    }
    unresolved = sum(n for k, n in t.items() if "unresolved" in k)
    return {
        "both_correct": t["correct", "correct"],
        "confirmatory_only": t["correct", "incorrect"],
        "arm_only": t["incorrect", "correct"],
        "neither": t["incorrect", "incorrect"],
        "unresolved": unresolved,
    }


def fig_transitions(s, out, ck, src):
    name = "fig_transitions_from_confirmatory"
    fig, ax = plt.subplots(figsize=(6.5, 2.7))
    fig.subplots_adjust(left=0.3, right=0.97, top=0.84, bottom=0.17)
    rows, ticks, y = [], [], 0.0
    for arm in ARMS[1:]:
        for rep in REPS:
            c = counts(s, arm, rep)
            ck.ok(name, f"{arm} {rep} counts sum to 305", sum(c.values()) == 305)
            left = ax.barh(y, -c["confirmatory_only"], color=COL[rep], height=0.7)
            right = ax.barh(
                y,
                c["arm_only"],
                color="white",
                edgecolor=COL[rep],
                hatch="////",
                linewidth=0.8,
                height=0.7,
            )
            ck.close(
                name,
                f"{arm} {rep} bar widths",
                [left[0].get_width(), right[0].get_width()],
                [-c["confirmatory_only"], c["arm_only"]],
            )
            ax.annotate(
                str(c["confirmatory_only"]),
                (-c["confirmatory_only"], y),
                xytext=(-3, 0),
                textcoords="offset points",
                ha="right",
                va="center",
                fontsize=base.BASE - 1,
            )
            ax.annotate(
                str(c["arm_only"]),
                (c["arm_only"], y),
                xytext=(3, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=base.BASE - 1,
            )
            ticks.append((y, f"{LABEL[arm]}, {REPNAME[rep]}"))
            rows.append({"configuration": LABEL[arm], "representation": rep, **c})
            y -= 0.85
        y -= 0.45
    ax.set_yticks([t[0] for t in ticks], [t[1] for t in ticks])
    ax.axvline(0, color=COL["text"], linewidth=0.6)
    ax.set_xlim(-135, 40)
    ax.xaxis.set_major_formatter(lambda v, _: str(abs(int(v))))
    ax.set_xlabel("Questions changing correctness (of 305)")
    ax.text(
        0.0,
        1.03,
        "← correct only in confirmatory (solid)",
        transform=ax.transAxes,
        fontsize=base.BASE,
    )
    ax.text(
        1.0,
        1.03,
        "correct only in arm (hatched) →",
        transform=ax.transAxes,
        fontsize=base.BASE,
        ha="right",
    )
    base.style(ax)
    base.save(fig, out, name)
    diag.write_csv(src / f"{name}.csv", rows)
    return name


def fig_closed(s, out, ck, src):
    name = "fig_closed_book_against_confirmatory"
    fig, ax = plt.subplots(figsize=(6.5, 1.9))
    fig.subplots_adjust(left=0.16, right=0.97, top=0.64, bottom=0.24)
    parts = (
        ("both_correct", "Both correct", COL["text"]),
        ("confirmatory_only", "Open book only", "#8A99A6"),
        ("arm_only", "Closed book only", "#7FBFB9"),
        ("neither", "Neither", COL["neutral"]),
        ("unresolved", "Unresolved", COL["unresolved"]),
    )
    rows = []
    for i, rep in enumerate(REPS):
        c = counts(s, "closed_book", rep)
        start = 0
        for key, label, colour in parts:
            bar = ax.barh(
                -i, c[key], left=start, color=colour, height=0.65, label=label if i == 0 else None
            )
            ck.close(name, f"{rep} {key}", [bar[0].get_width()], [c[key]])
            if c[key] >= 14:
                ax.text(
                    start + c[key] / 2,
                    -i,
                    str(c[key]),
                    ha="center",
                    va="center",
                    fontsize=base.BASE - 0.5,
                    color="white" if key == "both_correct" else COL["text"],
                )
            start += c[key]
        ck.ok(name, f"{rep} sums to 305", start == 305)
        rows.append({"representation": rep, **c})
    ax.set_yticks([0, -1], [REPNAME[r] for r in REPS])
    ax.set_xlim(0, 305)
    ax.set_xlabel("Questions (of 305)")
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(-0.02, 1.02),
        ncols=5,
        fontsize=base.BASE - 0.5,
        handlelength=1.2,
        columnspacing=1.0,
    )
    base.style(ax, grid_axis=None)
    base.save(fig, out, name)
    diag.write_csv(src / f"{name}.csv", rows)
    return name


def captions(s, status):
    small = ", ".join(
        f"{LABEL['closed_book']}–confirmatory {rep}: both correct {c['both_correct']}, closed only {c['arm_only']}, unresolved {c['unresolved']}"
        for rep in REPS
        for c in [counts(s, "closed_book", rep)]
    )
    common = (
        "Exploratory deferred-arm analysis; descriptive 95% publication-cluster bootstrap intervals (39 publications, 10,000 resamples, "
        "seed 1572911995); repeat 1; 305 questions; AI-assisted single-researcher adjudication; incomplete masking. "
        + status
    )
    return {
        "fig_correctness_by_configuration": "Answer correctness by configuration and representation (item-weighted; counts are correct/evaluable). Closed book supplies no retrieved context. "
        + common,
        "fig_representation_contrasts": "(a) Paired JATS minus PDF_DOCLING correctness difference within each open-book configuration (complete pairs n). (b) That difference minus the confirmatory difference, on questions complete in all four cells. An interval including zero is not evidence of equivalence. "
        + common,
        "fig_transitions_from_confirmatory": "Matched questions whose correctness differs between the confirmatory configuration and each robustness configuration, within representation. Concordant and unresolved questions are not drawn (source data lists them). Counts are descriptive. "
        + common,
        "fig_closed_book_against_confirmatory": f"Closed-book against confirmatory open-book correctness on the same questions. Small segments are not labelled in the plot ({small}). A correct closed-book answer does not prove parametric knowledge, and an incorrect one does not show the model lacks it. "
        + common,
    }


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--stats", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--scenario", default="resolved|all_items")
    p.add_argument(
        "--status",
        default="Final: the approved conflict resolutions and the approved amendment are applied.",
    )
    a = p.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"{a.out} exists; outputs are write-once")
    s = json.loads((a.stats / "statistics.json").read_text())[a.scenario]
    src = a.out / "source_data"
    src.mkdir(parents=True)
    ck = base.Checks()
    names = [f(s, a.out, ck, src) for f in (fig_rates, fig_contrasts, fig_transitions, fig_closed)]
    text = captions(s, a.status)
    (a.out / "captions.md").write_text("\n\n".join(text[n] for n in names) + "\n", encoding="utf-8")
    (a.out / "validation_log.json").write_text(
        json.dumps(
            {
                "scenario": a.scenario,
                "statistics_sha256": base.sha256(a.stats / "statistics.json"),
                "checks": ck.log,
                "all_pass": all(c["pass"] for c in ck.log),
            },
            indent=1,
        )
    )
    (a.out / "environment.txt").write_text(
        f"python {platform.python_version()}\nmatplotlib {matplotlib.__version__}\nnumpy {np.__version__}\n"
    )
    print(f"{len(ck.log)} figure checks passed")


if __name__ == "__main__":
    main()
