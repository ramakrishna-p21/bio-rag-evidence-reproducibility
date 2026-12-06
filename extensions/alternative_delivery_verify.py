"""Independent recomputation of one configuration's delivery analysis. Standard library only: no
project module, estimator or integrated table of the analysis is used. Labels come from the
preserved approved files, the unmasked handle mapping, the published confirmatory analysis table
and the finalized correctness tables.

    python -I extensions/alternative_delivery_verify.py --out DIR --set 1 --published CSV --correctness DIR

The full-corpus configuration (--set 3) also needs --contexts and --context-root: reused labels and
chunk document identity are then derived from the frozen contexts and chunk records.
"""

import argparse
import csv
import hashlib
import itertools
import json
import random
from collections import Counter
from pathlib import Path

REPS = ("JATS", "PDF_DOCLING")
STATUSES = ("delivered", "not_delivered", "unresolved")
BASE = "confirmatory"
FULL_CORPUS, REUSED_COUNT = "scope_robustness", 261
SEED, RESAMPLES = 1572911995, 10_000
EXCLUDED = "q_fc2db90385b5416c827a24bb9313f8d2"
VALUE = {"delivered": 1, "not_delivered": 0, "correct": 1, "incorrect": 0}


def table(path):
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def percentile_interval(groups: list[list[float]], by_publication: bool):
    if len(groups) < 2:
        return [None, None]
    parts = [(sum(g) / len(g), 1) if by_publication else (sum(g), len(g)) for g in groups]
    generator = random.Random(SEED)
    means = []
    for _ in range(RESAMPLES):
        drawn = generator.choices(parts, k=len(parts))
        means.append(sum(a for a, _ in drawn) / sum(b for _, b in drawn))
    means.sort()
    return [means[250], means[9749]]


def reachable(values: list, weights: list[int]) -> tuple:
    """(smallest, largest) weighted sum by trying every assignment. None is an unknown of its own;
    equal strings are one unknown."""
    names = [f"#{n}" if v is None else v for n, v in enumerate(values)]
    unknown = sorted({k for k in names if isinstance(k, str)})
    found = []
    for choice in itertools.product((0, 1), repeat=len(unknown)):
        value = dict(zip(unknown, choice))
        found.append(sum(w * value.get(k, k) for w, k in zip(weights, names)))
    return min(found), max(found)


def summary(units: list[tuple[str, list]], weights: list[int]) -> dict:
    """units: (publication, labels as numbers, None or the name of a shared unknown)."""
    done, low, high, free_low, free_high = {}, {}, {}, [], []
    for paper, values in units:
        a, b = reachable(values, weights)
        low.setdefault(paper, []).append(a)
        high.setdefault(paper, []).append(b)
        a, b = reachable([None if isinstance(v, str) else v for v in values], weights)
        free_low.append(a)
        free_high.append(b)
        if all(isinstance(v, (int, float)) for v in values):
            done.setdefault(paper, []).append(sum(w * v for w, v in zip(weights, values)))
    flat = [x for g in done.values() for x in g]
    groups = [done[p] for p in sorted(done)]

    def over_all(side):
        return sum(sum(g) for g in side.values()) / len(units)

    def over_papers(side):
        return sum(sum(g) / len(g) for g in side.values()) / len(side)

    out = {
        "planned": len(units),
        "complete": len(flat),
        "publications": len(done),
        "estimate": sum(flat) / len(flat) if flat else None,
        "publication_weighted": sum(sum(g) / len(g) for g in groups) / len(groups)
        if flat
        else None,
        "bound_low": over_all(low),
        "bound_high": over_all(high),
        "pw_bound_low": over_papers(low),
        "pw_bound_high": over_papers(high),
        "unconstrained_bound_low": sum(free_low) / len(units),
        "unconstrained_bound_high": sum(free_high) / len(units),
    }
    out["ci_low"], out["ci_high"] = percentile_interval(groups, False) if flat else (None, None)
    out["pw_ci_low"], out["pw_ci_high"] = (
        percentile_interval(groups, True) if flat else (None, None)
    )
    return out


def current_decisions(preserved: Path) -> dict:
    """handle -> status. A revised approval replaces the historical one of the same batch."""
    out = {}
    for name in ("approved", "approved_revised"):
        for path in sorted((preserved / name).glob("*.json")):
            out.update({r["handle"]: r["status"] for r in json.loads(path.read_bytes())})
    return out


class Compare:
    def __init__(self):
        self.values, self.failed = 0, []

    def __call__(self, where: str, mine, theirs):
        self.values += 1
        if isinstance(mine, float) and isinstance(theirs, (int, float)):
            same = abs(mine - theirs) < 1e-12
        else:
            same = mine == theirs
        if not same:
            self.failed.append(f"{where}: {mine!r} != {theirs!r}")

    def estimate(self, where: str, mine: dict, theirs: dict):
        for key, value in mine.items():
            self(f"{where} {key}", value, theirs[key])


def one(rows, **want):
    (hit,) = [r for r in rows if all(r[k] == v for k, v in want.items())]
    return hit


def check_retrieval(rows: list[dict], reported: dict, same: Compare, label: str) -> None:
    """Wrong-paper separation and designated-publication chunk share, from chunk identity."""
    keys = ("estimate", "publication_weighted", "ci_low", "ci_high", "pw_ci_low", "pw_ci_high")
    for rep in REPS:
        mine = sorted((r for r in rows if r["rep"] == rep), key=lambda r: r["item"])
        w = one(reported["wrong_paper"], representation=rep)
        missed = [r for r in mine if r["delivery"] == "not_delivered"]
        open_rows = [r for r in mine if r["delivery"] == "unresolved"]
        wrong = [r for r in missed if r["designated"] == 0]
        u_wrong = sum(r["designated"] == 0 for r in open_rows)
        for key, value in (
            ("observations", len(mine)),
            ("not_delivered", len(missed)),
            ("wrong_paper", len(wrong)),
            ("within_paper", len(missed) - len(wrong)),
            ("unresolved", len(open_rows)),
            ("unresolved_without_designated_chunk", u_wrong),
        ):
            same(f"{label} wrong paper {rep} {key}", value, w[key])
        if missed:
            value = summary([(r["paper"], [int(r["designated"] == 0)]) for r in missed], [1])
            for key in (*keys, "publications"):
                same(f"{label} wrong paper {rep} {key}", value[key], w[key])
        shares = [
            (len(wrong) + i) / (len(missed) + i + j)
            for i in range(u_wrong + 1)
            for j in range(len(open_rows) - u_wrong + 1)
            if len(missed) + i + j
        ]
        same(
            f"{label} wrong paper {rep} bounds",
            [min(shares), max(shares)] if shares else [None, None],
            [w["bound_low"], w["bound_high"]],
        )
        held = [r for r in mine if r["included"]]
        units = {
            "context": [(r["paper"], [r["designated"] / r["included"]]) for r in held],
            "chunk": [
                (r["paper"], [v])
                for r in held
                for v in [1] * r["designated"] + [0] * (r["included"] - r["designated"])
            ],
        }
        for unit, data in units.items():
            s = one(reported["designated_chunk_share"], representation=rep, unit=unit)
            value = summary(data, [1])
            for key in (*keys, "planned", "publications"):
                same(f"{label} chunk share {rep} {unit} {key}", value[key], s[key])
            same(f"{label} empty contexts {rep}", len(mine) - len(held), s["empty_contexts"])
            same(f"{label} chunks {rep}", sum(r["included"] for r in held), s["included_chunks"])
            same(
                f"{label} own chunks {rep}",
                sum(r["designated"] for r in held),
                s["designated_paper_chunks"],
            )


def check(rows: list[dict], reported: dict, arm: str, same: Compare, label: str) -> None:
    index = {(r["config"], r["rep"], r["item"]): r for r in rows}
    items = sorted({r["item"] for r in rows})
    paper = {r["item"]: r["paper"] for r in rows}
    same(f"{label} questions", len(items), reported["questions"])
    same(f"{label} publications", len(set(paper.values())), reported["publications"])

    def d(config, rep, item):
        r = index[config, rep, item]
        value = VALUE.get(r["delivery"])
        # a reused label is the same unknown in both configurations
        return (
            f"reused/{rep}/{item}"
            if value is None and index[arm, rep, item].get("reused")
            else value
        )

    def units(columns, chosen=items):
        return [(paper[i], [d(c, r, i) for c, r in columns]) for i in chosen]

    four = [
        i
        for i in items
        if all(index[c, r, i]["delivery"] != "unresolved" for c in (BASE, arm) for r in REPS)
    ]
    for config in (BASE, arm):
        for rep in REPS:
            mine = [index[config, rep, i] for i in items]
            r = one(reported["rates"], configuration=config, representation=rep)
            same.estimate(f"{label} rate {config} {rep}", summary(units([(config, rep)]), [1]), r)
            for status in STATUSES:
                same(
                    f"{label} rate {config} {rep} {status}",
                    sum(x["delivery"] == status for x in mine),
                    r[status],
                )
            cross = Counter((x["delivery"], x["correctness"]) for x in mine)
            for x in reported["delivery_by_correctness"]:
                if (x["configuration"], x["representation"]) == (config, rep):
                    same(
                        f"{label} cross {config} {rep}",
                        cross[x["delivery"], x["correctness"]],
                        x["observations"],
                    )
            for status in STATUSES:
                group = [x for x in mine if x["delivery"] == status]
                if group:
                    value = summary(
                        [(x["paper"], [VALUE.get(x["correctness"])]) for x in group], [1]
                    )
                    same.estimate(
                        f"{label} correctness given {config} {rep} {status}",
                        value,
                        one(
                            reported["correctness_by_delivery"],
                            configuration=config,
                            representation=rep,
                            delivery=status,
                        ),
                    )
            r = one(reported["discordance"], configuration=config, representation=rep)
            same(
                f"{label} correct without evidence {config} {rep}",
                cross["not_delivered", "correct"],
                r["correct_without_delivered_evidence"],
            )
            same(
                f"{label} incorrect with evidence {config} {rep}",
                cross["delivered", "incorrect"],
                r["incorrect_with_delivered_evidence"],
            )
        columns = [(config, rep) for rep in REPS]
        for population, chosen in (("own_pairs", items), ("four_cell_set", four)):
            same.estimate(
                f"{label} difference {config} {population}",
                summary(units(columns, chosen), [1, -1]),
                one(
                    reported["representation_difference"],
                    configuration=config,
                    population=population,
                ),
            )
        pairs = Counter(
            (index[config, REPS[0], i]["delivery"], index[config, REPS[1], i]["delivery"])
            for i in items
        )
        for x in reported["representation_pair_counts"]:
            if x["configuration"] == config:
                same(f"{label} pairs {config}", pairs[x[REPS[0]], x[REPS[1]]], x["questions"])
    columns = [(arm, REPS[0]), (arm, REPS[1]), (BASE, REPS[0]), (BASE, REPS[1])]
    same.estimate(
        f"{label} change in difference",
        summary(units(columns), [1, -1, -1, 1]),
        reported["change_in_representation_difference"],
    )
    for rep in REPS:
        same.estimate(
            f"{label} within {rep}",
            summary(units([(BASE, rep), (arm, rep)]), [-1, 1]),
            one(reported["within_change"], representation=rep),
        )
        both = [(index[BASE, rep, i], index[arm, rep, i]) for i in items]
        found = Counter((a["delivery"], b["delivery"]) for a, b in both)
        t = one(reported["transitions"], representation=rep)
        for a in STATUSES:
            for b in STATUSES:
                same(f"{label} transition {rep} {a} {b}", found[a, b], t["table"][a][b])
        same(f"{label} recoveries {rep}", found["not_delivered", "delivered"], t["recovered"])
        same(f"{label} losses {rep}", found["delivered", "not_delivered"], t["new_failure"])
        joint = Counter(
            (a["delivery"], b["delivery"], a["correctness"], b["correctness"]) for a, b in both
        )
        for x in reported["joint_transitions"]:
            if x["representation"] == rep:
                key = tuple(
                    x[k]
                    for k in (
                        "delivery_confirmatory",
                        "delivery_configuration",
                        "correctness_confirmatory",
                        "correctness_configuration",
                    )
                )
                same(f"{label} joint {rep} {key}", joint[key], x["questions"])
    if arm == FULL_CORPUS:
        check_retrieval([r for r in rows if r["config"] == arm], reported, same, label)


def retrieval_evidence(contexts: Path, root: Path, arm: str):
    """(item, representation) -> (exact text, ordered chunk content without configuration,
    chunk publications) for the configuration and the confirmatory one."""
    chunks = {}
    for path in (root / "corpus/derived/phase5/chunk_set").glob("*.json"):
        if path.name.endswith(".build.json"):
            continue
        value = json.loads(path.read_bytes())
        lines = (root / value["chunks"]["logical_ref"]).read_text(encoding="utf-8").splitlines()
        for chunk_id, line in zip(value["chunk_ids"], lines, strict=True):
            record = json.loads(line)
            record.pop("configuration")
            chunks[chunk_id] = record
    out = {}
    for r in json.loads(contexts.read_bytes())["records"]:
        if r["matrix_arm"] in (arm, BASE):
            raw = (root / r["context_record"]["logical_ref"]).read_bytes()
            if hashlib.sha256(raw).hexdigest() != r["context_record"]["sha256"]:
                raise SystemExit("context record differs from the frozen package")
            held = [chunks[c] for c in json.loads(raw)["included_chunk_ids"]]
            out[r["matrix_arm"], r["item_id"], r["condition"]] = (
                r["context"],
                held,
                [c["input"]["paper_id"] for c in held],
            )
    return out


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="private evaluation folder")
    parser.add_argument("--set", type=int, default=1)
    parser.add_argument("--published", type=Path, required=True)
    parser.add_argument("--correctness", type=Path, required=True)
    parser.add_argument("--contexts", type=Path, help="full corpus: frozen contexts.json")
    parser.add_argument("--context-root", type=Path, help="full corpus: published record root")
    args = parser.parse_args(argv)
    folder = args.out / f"analysis/set_{args.set}"
    reported = json.loads((folder / "results/statistics.json").read_bytes())
    arm = reported["configuration"]

    approved = current_decisions(args.out / f"ingest/set_{args.set}/preserved")
    mapping = table(args.out / f"key_unmasked_DO_NOT_UPLOAD/set_{args.set}_mapping.csv")
    published = {
        (r["item_id"], r["condition"]): r
        for r in table(args.published)
        if r["matrix_arm"] == BASE and r["repeat_index"] == "1"
    }
    correctness, paper = {}, {}
    for name in ("deferred_correctness.csv", "confirmatory_correctness_as_published.csv"):
        for r in table(args.correctness / name):
            if r["arm"] in (arm, BASE) and r["repeat"] == "1":
                correctness[r["arm"], r["item_id"], r["representation"]] = r["correctness"]
                paper[r["item_id"]] = r["paper_id"]
    labels = {(m["item_id"], m["representation"]): approved[m["handle"]] for m in mapping}
    same = Compare()
    same("approved judgments", len(approved), len(mapping))
    same("one new judgment per mapped observation", len(labels), len(mapping))
    evidence, reused = {}, set()
    if arm == FULL_CORPUS:
        evidence = retrieval_evidence(args.contexts, args.context_root, arm)
        reused = {(i, r) for c, i, r in correctness if c == arm} - set(labels)
        same("reused observations", len(reused), REUSED_COUNT)
        for item, rep in sorted(reused):
            same(
                f"reused context identical {item} {rep}",
                evidence[arm, item, rep][:2],
                evidence[BASE, item, rep][:2],
            )
            labels[item, rep] = published[item, rep]["stage_b_status"]
    rows = []
    for (item, rep), status in labels.items():
        for config, value in ((arm, status), (BASE, published[item, rep]["stage_b_status"])):
            row = {
                "config": config,
                "rep": rep,
                "item": item,
                "paper": paper[item],
                "delivery": value,
                "correctness": correctness[config, item, rep],
                "reused": (item, rep) in reused,
            }
            if evidence:
                held = evidence[config, item, rep][2]
                row |= {"included": len(held), "designated": held.count(paper[item])}
            rows.append(row)
    same("mapped publications", all(paper[m["item_id"]] == m["paper_id"] for m in mapping), True)
    check(rows, reported["primary"], arm, same, "primary")
    check(
        [r for r in rows if r["item"] != EXCLUDED],
        reported["excluding_source_inconsistent_item"],
        arm,
        same,
        "excluding",
    )
    value = {
        "all_pass": not same.failed,
        "values_compared": same.values,
        "failed": same.failed[:50],
        "statistics_sha256": hashlib.sha256(
            (folder / "results/statistics.json").read_bytes()
        ).hexdigest(),
    }
    with open(folder / "validation/independent_recomputation.json", "x") as handle:
        handle.write(json.dumps(value, indent=1) + "\n")
    print(json.dumps(value, indent=1))
    if same.failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
