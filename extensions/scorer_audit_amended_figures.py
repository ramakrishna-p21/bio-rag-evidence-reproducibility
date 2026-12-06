"""Amended scorer-audit figure: redraw the secondary-scoring figure from the amended audit (system python3, matplotlib).

/usr/bin/python3 extensions/scorer_audit_amended_figures.py [--closure DIR] [--out DIR]
"""

import argparse
import json
import platform
from pathlib import Path

import diagnostics_figures as diag
import locations as L
import matplotlib
import numpy as np
import reformulation_figures as base

NAME = "fig_secondary_scoring_amended"
CAPTION = (
    "Secondary semantic-scoring sensitivity for the question-reformulation experiment after the approved audit amendment "
    "(24 base questions, 720 reformulations per representation; frozen primary scoring unchanged). (a) Question-weighted correctness with 95% cluster-bootstrap intervals "
    "under frozen primary scoring and two secondary scenarios crediting the 98 approved format/scorer-limitation observations; the conservative scenario keeps the 17 "
    "ambiguous observations incorrect, the optimistic one credits them. (b) Paired JATS minus PDF_DOCLING correctness difference (24 questions, 720/720 pairs) with 95% "
    "intervals, and the range of point estimates when the 16 ambiguous observations in evaluable pairs are assigned adversarially across representations (a range of point "
    "estimates, not a confidence interval). (c) Credited observations fall in four base questions and ambiguous ones in three, five in all (publication ids shown); hatched = ambiguous. One of these "
    "(a source-inconsistent item) has a reference taken from article prose that its source table does not fully support; credit there means agreement with the frozen reference only. "
    "AI-assisted classifications approved by a single researcher; a targeted relaxation of identified scorer limitations, not a validated rescoring of every response."
)


def main(argv=None):
    data = L.EXTENSION_DATA
    p = argparse.ArgumentParser()
    p.add_argument("--closure", type=Path, default=data / f"{L.MECHANISM}/closure")
    p.add_argument("--out", type=Path, default=data / f"{L.MECHANISM}/closure/figures")
    a = p.parse_args(argv)
    ck = base.Checks()
    diag.fig_scoring(a.closure, a.out, ck, name=NAME, tidy=True)
    (a.out / "captions.md").write_text(CAPTION + "\n", encoding="utf-8")
    (a.out / "validation_log.json").write_text(
        json.dumps(
            {"checks": ck.log, "all_pass": all(c["pass"] for c in ck.log), "n": len(ck.log)},
            indent=1,
        ),
        encoding="utf-8",
    )
    inputs = ("audit/secondary_scenarios.json", "audit/audit_integrated_observations.csv")
    (a.out / "input_artifact_hashes.json").write_text(
        json.dumps({i: base.sha256(a.closure / i) for i in inputs}, indent=1), encoding="utf-8"
    )
    (a.out / "environment.txt").write_text(
        f"python {platform.python_version()}\nmatplotlib {matplotlib.__version__}\nnumpy {np.__version__}\n",
        encoding="utf-8",
    )
    assert all(c["pass"] for c in ck.log)
    print(f"{len(ck.log)} checks passed")


if __name__ == "__main__":
    main()
