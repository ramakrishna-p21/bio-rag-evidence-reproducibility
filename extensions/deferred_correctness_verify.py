"""Independent recomputation of every final deferred correctness estimate (system python3 + numpy).

Rebuilds all labels from the approved CSVs, keys, observation inventory and published scores without
importing deferred_correctness; its own pivot, normalization and bootstrap generator. Counts, point
estimates, denominators and bounds must agree exactly; interval ends within Monte Carlo tolerance.

    /usr/bin/python3 extensions/deferred_correctness_verify.py BASE_CSV CONFLICT_DIR OUT_JSON
"""

import csv
import hashlib
import json
import os
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


class L:
    """Roots of the private data, repeated here so that this check imports no project module."""

    EXTENSION_DATA = Path(os.environ.get("BIORAG_EXTENSION_DATA", "extension_data"))
    ORIGINAL_DATA = Path(os.environ.get("BIORAG_ORIGINAL_DATA", "original_data"))
    DEFERRED_BATCH = "pass4"
    MECHANISM = "pass13"
    DEFERRED = "pass14"
    SPLITTING = "pass15"


DEFERRED_DIR = L.EXTENSION_DATA / L.DEFERRED
EVAL = L.ORIGINAL_DATA / "evaluation/final_test"
PUB = EVAL / "stage_a_published_seed20261124"
BATCH = L.EXTENSION_DATA / f"{L.DEFERRED_BATCH}/batch_extract/run_cb6ff67181325a2fa13575029f8b1912"
SOURCE = "q_fc2db90385b5416c827a24bb9313f8d2"
EXPECTATIONS_SHA256 = "a5c7ec4aa0d9923df2c40809664590e848a7740f2f1ba01b96608cfd84b4d74f"


def private(section):
    """Case-specific expectations: a private file, checked against its pinned hash."""
    path = Path(
        os.environ.get(
            "BIORAG_PRIVATE_EXPECTATIONS", L.EXTENSION_DATA / "private_expectations.json"
        )
    )
    data = path.read_bytes()
    assert hashlib.sha256(data).hexdigest() == EXPECTATIONS_SHA256, "private expectations pin"
    return json.loads(data)[section]


EXPECTED = private("deferred_correctness")
SUPPLEMENT = set(EXPECTED["supplement"])
BIN = {"correct": 1, "incorrect": 0}
J, P = "JATS", "PDF_DOCLING"
ARMS = ("confirmatory", "dense_robustness", "chunk_robustness", "scope_robustness")


def rcsv(p):
    with open(p, encoding="utf-8-sig", newline="") as h:
        return list(csv.DictReader(h))


base = {r["packet_id"]: r["status"] for r in rcsv(sys.argv[1])}
conflict = Path(sys.argv[2])
primary = dict(base)
for r in rcsv(conflict / "pass14_conflict_resolutions_approved.csv"):
    assert r["resolution"] == EXPECTED["resolution"]
    primary[r["packet_id"]] = EXPECTED["held_status"]
for amendment_file in sorted(conflict.glob("pass14_*_approved_amendment.csv")):
    for r in rcsv(amendment_file):
        primary[r["packet_id"]] = r["approved_status"]
assert Counter(primary.values()) == {"correct": 56, "incorrect": 190, "non_evaluable": 5}

packet = {}
for key in (
    DEFERRED_DIR / "stage_c_key_unmasked_DO_NOT_UPLOAD/stage_c_key_unmasked.csv",
    DEFERRED_DIR / "pre_review/key_unmasked_DO_NOT_UPLOAD/supplement_key_unmasked.csv",
):
    for r in rcsv(key):
        if r["packet_id"] in base:
            packet.update({o: r["packet_id"] for o in r["observation_keys"].split()})
observations = rcsv(DEFERRED_DIR / "revalidation/observations.csv")
assert (
    len(observations) == 2745
    and sum(r["observation_key"] in packet and not r["stage_c_basis"] for r in observations) == 552
)

scores = {}
for f in (PUB / "evaluation/stage_c/stage_c_score").glob("*.json"):
    v = json.loads(f.read_bytes())
    if "observation_key" in v and (v["basis"] == "reviewer" or v["observation_key"] not in scores):
        scores[v["observation_key"]] = v["status"]
generations = {}
for f in BATCH.glob("results/*.json"):
    g = json.loads(f.read_bytes())["generation_result"]
    generations[g["observation_key"]] = g
confirmatory = [g for g in generations.values() if g["matrix_arm"] == "confirmatory"]
klass = {r["item_id"]: r["answer_class"] for r in observations}
paper = {r["item_id"]: r["paper_id"] for r in observations}


def values(labels, unknown_supplement):
    v = {}
    for r in observations:
        o = r["observation_key"]
        p = None if r["stage_c_basis"] else packet[o]
        if p:
            status = None if unknown_supplement and p in SUPPLEMENT else labels[p]
        else:
            status = r["stage_c_status"]
        rep = "" if r["arm"] == "closed_book" else r["representation"]
        v[r["arm"], rep, r["item_id"], int(r["repeat"])] = BIN.get(status)
    for g in confirmatory:
        v["confirmatory", g["representation_or_condition"], g["item_id"], g["repeat_index"]] = (
            BIN.get(scores[g["observation_key"]])
        )
    return v


def recompute(v, items, terms, repeat=1):
    by, low, high = defaultdict(list), 0, 0
    for i in items:
        vals = [v[a, r, i, repeat] for a, r, _ in terms]
        low += sum(s * (x if x is not None else int(s < 0)) for (_, _, s), x in zip(terms, vals))
        high += sum(s * (x if x is not None else int(s > 0)) for (_, _, s), x in zip(terms, vals))
        if None not in vals:
            by[paper[i]].append(sum(s * x for (_, _, s), x in zip(terms, vals)))
    papers = sorted(by)
    sums = np.array([sum(by[p]) for p in papers], float)
    ns = np.array([len(by[p]) for p in papers], float)
    draw = np.random.default_rng(7).integers(0, len(papers), (100_000, len(papers)))
    item = sums[draw].sum(1) / ns[draw].sum(1)
    pw = (sums / ns)[draw].mean(1)
    return {
        "planned": len(items),
        "complete": int(ns.sum()),
        "publications": len(papers),
        "estimate": sums.sum() / ns.sum(),
        "publication_weighted": (sums / ns).mean(),
        "bound_low": low / len(items),
        "bound_high": high / len(items),
        "ci_low": np.quantile(item, 0.025),
        "ci_high": np.quantile(item, 0.975),
        "pw_ci_low": np.quantile(pw, 0.025),
        "pw_ci_high": np.quantile(pw, 0.975),
    }


stats = json.loads((DEFERRED_DIR / "closure_stage_c/final/statistics/statistics.json").read_text())
n_estimates, n_counts, worst, worst_class = 0, 0, 0.0, 0.0


def compare(theirs, mine, small=False):
    global n_estimates, worst, worst_class
    for k in ("planned", "complete", "publications"):
        assert theirs[k] == mine[k], (k, theirs, mine)
    for k in ("estimate", "publication_weighted", "bound_low", "bound_high"):
        assert abs(theirs[k] - mine[k]) < 1e-12, (k, theirs, mine)
    gap = max(abs(theirs[k] - mine[k]) for k in ("ci_low", "ci_high", "pw_ci_low", "pw_ci_high"))
    if small:
        worst_class = max(worst_class, gap)
    else:
        worst = max(worst, gap)
    n_estimates += 1


def row(table, **want):
    hit = [r for r in table if all(r[k] == x for k, x in want.items())]
    assert len(hit) == 1, want
    return hit[0]


NAME = {1: "correct", 0: "incorrect", None: "unresolved"}
for scenario, s in stats.items():
    treatment, sensitivity = scenario.split("|")
    v = values(
        primary if treatment == "resolved" else base,
        sensitivity == "supplement_dependent_unresolved",
    )
    items = sorted(
        i
        for i in paper
        if not (sensitivity == "excluding_source_inconsistent_item" and i == SOURCE)
    )
    configs = [(a, r) for a in ARMS for r in (J, P)] + [("closed_book", "")]
    for a, r in configs:
        t = row(s["rates"], arm=a, representation=r)
        compare(t, recompute(v, items, [(a, r, 1)]))
        c = Counter(v[a, r, i, 1] for i in items)
        assert (t["correct"], t["incorrect"], t["unresolved"]) == (c[1], c[0], c[None])
    for a in ARMS:
        compare(
            row(s["representation_contrasts"], arm=a), recompute(v, items, [(a, J, 1), (a, P, -1)])
        )
        c = Counter((v[a, J, i, 1], v[a, P, i, 1]) for i in items)
        t = row(s["representation_pair_counts"], arm=a)
        assert (t["both_correct"], t["jats_only"], t["pdf_only"], t["neither"]) == (
            c[1, 1],
            c[1, 0],
            c[0, 1],
            c[0, 0],
        )
        assert t["pair_unresolved"] == len(items) - c[1, 1] - c[1, 0] - c[0, 1] - c[0, 0]
        n_counts += 5
    for a in ARMS[1:]:
        compare(
            row(s["change_in_representation_contrast"], arm=a),
            recompute(
                v, items, [(a, J, 1), (a, P, -1), ("confirmatory", J, -1), ("confirmatory", P, 1)]
            ),
        )
    for a in (*ARMS[1:], "closed_book"):
        for r in (J, P):
            own = "" if a == "closed_book" else r
            compare(
                row(
                    s["matched_against_confirmatory"],
                    comparison=f"{a} minus confirmatory",
                    representation=r,
                ),
                recompute(v, items, [(a, own, 1), ("confirmatory", r, -1)]),
            )
            c = Counter((v["confirmatory", r, i, 1], v[a, own, i, 1]) for i in items)
            for x in (1, 0, None):
                for y in (1, 0, None):
                    assert (
                        row(
                            s["transitions"],
                            arm=a,
                            representation=r,
                            confirmatory=NAME[x],
                            arm_state=NAME[y],
                        )["items"]
                        == c[x, y]
                    )
                    n_counts += 1
    for k in sorted({klass[i] for i in items}):
        sel = [i for i in items if klass[i] == k]
        compare(
            row(s["closed_book_by_answer_class"], answer_class=k),
            recompute(v, sel, [("closed_book", "", 1)]),
            small=True,
        )
    for n in (1, 2, 3):
        compare(
            row(s["closed_book_by_repeat"], repeat=n),
            recompute(v, items, [("closed_book", "", 1)], n),
        )

    def identity(g):
        if g["status"] != "completed" or g["parse_status"] == "unparseable" or g["abstained"]:
            return None

        def norm(x):
            if isinstance(x, str):  # noqa: B023
                return " ".join(unicodedata.normalize("NFC", x).split())  # noqa: B023
            return [norm(y) for y in x] if isinstance(x, list) else x  # noqa: B023

        return json.dumps(norm(g["answer"]), sort_keys=True)

    by_item = defaultdict(dict)
    for g in generations.values():
        if g["matrix_arm"] == "closed_book" and g["item_id"] in items:
            by_item[g["item_id"]][g["repeat_index"]] = g
    cc = Counter()
    for i in items:
        res = [by_item[i][n] for n in (1, 2, 3)]
        ids = [identity(g) for g in res]
        state = [v["closed_book", "", i, n] for n in (1, 2, 3)]
        cc["items"] += 1
        cc["raw_output_identical"] += len({g["raw_output"] for g in res}) == 1
        cc["typed_answer_comparable"] += None not in ids
        cc["typed_answer_identical"] += None not in ids and len(set(ids)) == 1
        cc["correctness_evaluable_all_three"] += None not in state
        cc["correctness_discordant"] += None not in state and len(set(state)) > 1
        cc["repeat1_abstained"] += bool(res[0]["abstained"])
        cc["repeat1_unparseable"] += res[0]["parse_status"] == "unparseable"
    for k, x in s["closed_book_consistency"].items():
        assert cc[k] == x, (scenario, k, cc[k], x)
        n_counts += 1

assert len(stats) == 6 and worst < 0.01 and worst_class < 0.06, (len(stats), worst, worst_class)
out = {
    "all_pass": True,
    "scenarios": list(stats),
    "estimates_compared": n_estimates,
    "counts_compared": n_counts,
    "largest_interval_end_difference": float(worst),
    "largest_answer_class_interval_end_difference": float(worst_class),
}
with open(sys.argv[3], "x") as h:
    json.dump(out, h, indent=1)
print(out)
