"""Independent recomputation of the splitting delivery results from retained inputs.

Standard library only; nothing from splitting_delivery, deferred_correctness or the project package. Baseline
labels come from the 610 published judgment files, new labels from the approved decision files
(not the stored records), the reuse decision from the context bytes and ordered chunk identities,
mechanism stages from the frozen mechanism analysis decision file. Bounds are enumerated exhaustively and the
bootstrap is written again. The main outputs are read only to be compared.

    python3 extensions/splitting_delivery_verify.py [--closure DIR]
"""

import argparse
import csv
import functools
import hashlib
import itertools
import json
import math
import operator
import os
import random
from collections import Counter, defaultdict
from pathlib import Path


class L:
    """Roots of the private data, repeated here so that this check imports no project module."""

    EXTENSION_DATA = Path(os.environ.get("BIORAG_EXTENSION_DATA", "extension_data"))
    ORIGINAL_DATA = Path(os.environ.get("BIORAG_ORIGINAL_DATA", "original_data"))
    DEFERRED_BATCH = "pass4"
    MECHANISM = "pass13"
    DEFERRED = "pass14"
    SPLITTING = "pass15"


D = L.EXTENSION_DATA
RD = L.ORIGINAL_DATA
FINAL = RD / "evaluation/final_test"
PUBLISHED = FINAL / "stage_b_inputs_seed731902/published"
ORIGINAL = FINAL / "stage_b_inputs_seed731902/contexts.json"
JUDGMENTS = FINAL / "stage_a_published_seed20261124/evaluation/stage_b/stage_b_judgment"
OUT = D / f"{L.SPLITTING}"
REPS = ("JATS", "PDF_DOCLING")
WHENS = ("baseline", "intervention")
SEED, DRAWS = 1572911995, 10_000
VALUE = {"delivered": 1, "not_delivered": 0}


def load(path):
    return json.loads(Path(path).read_bytes())


def table(path):
    with open(path, encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def interval(clusters: dict, weighting: str):
    papers = sorted(clusters)
    if len(papers) < 2:
        return None, None
    rng, draws = random.Random(SEED), []
    for _ in range(DRAWS):
        picked = [clusters[papers[i]] for i in rng.choices(range(len(papers)), k=len(papers))]
        if weighting == "item":
            draws.append(sum(map(sum, picked)) / sum(map(len, picked)))
        else:
            draws.append(sum(sum(v) / len(v) for v in picked) / len(picked))
    draws.sort()
    return draws[250], draws[9749]


def measure(units: list) -> dict:
    """units: (publication, [(coefficient, label, unknown name)])."""
    complete = defaultdict(list)
    tight, loose = defaultdict(list), defaultdict(list)
    for n, (paper, slots) in enumerate(units):
        for target, names in (
            (tight, [s[2] for s in slots]),
            (loose, [f"{n}.{i}" for i in range(len(slots))]),
        ):
            free = sorted({k for (c, v, _), k in zip(slots, names) if v == "unresolved"})
            seen = []
            for bits in itertools.product((0, 1), repeat=len(free)):
                chosen = dict(zip(free, bits))
                seen.append(
                    sum(
                        c * (chosen[k] if v == "unresolved" else VALUE[v])
                        for (c, v, _), k in zip(slots, names)
                    )
                )
            target[paper].append((min(seen), max(seen)))
        if all(v != "unresolved" for _, v, _ in slots):
            complete[paper].append(sum(c * VALUE[v] for c, v, _ in slots))
    flat = functools.reduce(operator.iadd, complete.values(), [])
    n = len(units)

    def total(groups, side):
        return sum(x[side] for g in groups.values() for x in g) / n

    def by_paper(groups, side):
        return sum(sum(x[side] for x in g) / len(g) for g in groups.values()) / len(groups)

    result = {
        "planned": n,
        "planned_publications": len(tight),
        "complete": len(flat),
        "publications": len(complete),
        "estimate": sum(flat) / len(flat) if flat else None,
        "publication_weighted": sum(sum(v) / len(v) for v in complete.values()) / len(complete)
        if complete
        else None,
        "bound_low": total(tight, 0),
        "bound_high": total(tight, 1),
        "unconstrained_bound_low": total(loose, 0),
        "unconstrained_bound_high": total(loose, 1),
        "pw_bound_low": by_paper(tight, 0),
        "pw_bound_high": by_paper(tight, 1),
    }
    result["ci_low"], result["ci_high"] = interval(complete, "item") if flat else (None, None)
    result["pw_ci_low"], result["pw_ci_high"] = (
        interval(complete, "publication") if flat else (None, None)
    )
    return result


def inputs(checks):
    """(item, representation) -> paper, labels, changed flag, from retained inputs."""
    original = {
        (r["item_id"], r["condition"]): r
        for r in load(ORIGINAL)["records"]
        if r["matrix_arm"] == "confirmatory"
    }
    judged = {}
    files = [p for p in JUDGMENTS.glob("*.json") if not p.name.endswith(".build.json")]
    for path in files:
        j = load(path)
        context = load(PUBLISHED / j["context"]["logical_ref"])
        judged[j["item_id"], j["representation"]] = (
            j["status"],
            context["exact_context"],
            context["included_chunk_ids"],
        )
    checks(
        "610 published baseline judgments, one per combination",
        len(files) == 610 and set(judged) == set(original),
    )
    after = {
        (r["item_id"], r["representation"]): r
        for r in load(OUT / "intervention/contexts.json")["records"]
    }
    folder = OUT / "stage_b_ingest/coordinated_v1/preserved/handoff/approved_for_ingestion"
    approval = load(OUT / "stage_b_ingest/coordinated_v1/approval_record.json")
    decisions = {}
    for batch, entry in approval["batches"].items():
        (path,) = list(folder.glob(f"{batch}_*.json"))
        checks(
            f"{batch} approved bytes",
            hashlib.sha256(path.read_bytes()).hexdigest() == entry["approved_sha256"],
        )
        for record in load(path):
            decisions[record["handle"]] = record["status"]
    mapping = {
        (m["item_id"], m["representation"]): m["handle"]
        for m in table(OUT / "stage_b_key_unmasked_DO_NOT_UPLOAD/mapping.csv")
    }
    data = {}
    for key, o in original.items():
        status, text, included = judged[key]
        new = after[key]
        checks.quiet(f"original context bytes {key}", text == o["context"])
        same = new["context"] == text and new["included_chunk_ids"] == included
        checks.quiet(f"review entry exactly when changed {key}", same == (key not in mapping))
        data[key] = {
            "paper": o["paper_id"],
            "changed": not same,
            "baseline": status,
            "intervention": status if same else decisions[mapping[key]],
        }
    checks("context bytes and review membership on all 610", not checks.failed)
    checks(
        "445 decisions, each used once",
        len(decisions) == 445 and sorted(mapping.values()) == sorted(decisions),
    )
    new = Counter(v["intervention"] for v in data.values() if v["changed"])
    old = Counter(v["intervention"] for v in data.values() if not v["changed"])
    checks(
        "445 new (424/20/1) and 165 reused with 3 unresolved",
        (new["delivered"], new["not_delivered"], new["unresolved"]) == (424, 20, 1)
        and sum(old.values()) == 165
        and old["unresolved"] == 3,
    )
    return data


class Checks:
    def __init__(self):
        self.log, self.failed, self.compared = [], [], 0

    def __call__(self, name, ok):
        self.log.append({"check": name, "pass": bool(ok)})
        if not ok:
            self.failed.append(name)

    def quiet(self, name, ok):
        if not ok:
            self(name, False)

    def same(self, name, mine, theirs):
        """Every key recomputed here must equal the main output."""
        wrong = []
        for key, value in mine.items():
            other = theirs.get(key)
            self.compared += 1
            if isinstance(value, float) and isinstance(other, (int, float)):
                if not math.isclose(value, other, abs_tol=1e-12):
                    wrong.append(f"{key} {value} {other}")
            elif value != other:
                wrong.append(f"{key} {value} {other}")
        self(name + (": " + "; ".join(wrong) if wrong else ""), not wrong)


def slot(data, key, when, coefficient):
    record = data[key]
    name = f"{key}{when if record['changed'] else 'shared'}"
    return coefficient, record[when], name


def recompute(data, published, checks, label):
    items = sorted({i for i, _ in data})
    checks(
        f"{label}: population",
        (published["questions"], published["observations"], published["publications"])
        == (len(items), len(data), len({v["paper"] for v in data.values()})),
    )
    for rep in REPS:
        keys = [(i, rep) for i in items]
        paired = [
            k for k in keys if "unresolved" not in (data[k]["baseline"], data[k]["intervention"])
        ]
        for population, group in (("marginal_evaluable", keys), ("paired_complete", paired)):
            for when in WHENS:
                mine = measure([(data[k]["paper"], [slot(data, k, when, 1)]) for k in group])
                mine |= {s: sum(data[k][when] == s for k in group) for s in (*VALUE, "unresolved")}
                (theirs,) = [
                    r
                    for r in published["rates"]
                    if (r["representation"], r["population"], r["when"]) == (rep, population, when)
                ]
                checks.same(f"{label}: rate {rep} {population} {when}", mine, theirs)
        mine = measure(
            [
                (
                    data[k]["paper"],
                    [slot(data, k, "baseline", -1), slot(data, k, "intervention", 1)],
                )
                for k in keys
            ]
        )
        (theirs,) = [r for r in published["within"] if r["representation"] == rep]
        checks.same(f"{label}: within effect {rep}", mine, theirs)
        for subset, group in (
            ("all", keys),
            ("context_changed", [k for k in keys if data[k]["changed"]]),
            ("context_unchanged", [k for k in keys if not data[k]["changed"]]),
        ):
            cells = Counter((data[k]["baseline"], data[k]["intervention"]) for k in group)
            statuses = (*VALUE, "unresolved")
            mine = {
                "n": len(group),
                "delivered_both": cells["delivered", "delivered"],
                "not_delivered_both": cells["not_delivered", "not_delivered"],
                "recovered": cells["not_delivered", "delivered"],
                "new_failure": cells["delivered", "not_delivered"],
                "unresolved_transition": sum(n for k, n in cells.items() if "unresolved" in k),
                "table": {b: {a: cells[b, a] for a in statuses} for b in statuses},
            }
            (theirs,) = [
                r
                for r in published["transitions"]
                if (r["representation"], r["subset"]) == (rep, subset)
            ]
            checks.same(f"{label}: transitions {rep} {subset}", mine, theirs)
            checks(
                f"{label}: transition identity {rep} {subset}",
                sum(
                    mine[k]
                    for k in (
                        "delivered_both",
                        "not_delivered_both",
                        "recovered",
                        "new_failure",
                        "unresolved_transition",
                    )
                )
                == len(group),
            )

    def contrast(group, whens, signs):
        units = [
            (
                data[i, "JATS"]["paper"],
                [
                    slot(data, (i, rep), when, sign * (1 if rep == "JATS" else -1))
                    for when, sign in zip(whens, signs)
                    for rep in REPS
                ],
            )
            for i in group
        ]
        return measure(units)

    four = [i for i in items if all(data[i, r][w] != "unresolved" for r in REPS for w in WHENS)]
    for name, group, whens, signs in (
        ("baseline_own_pairs", items, ("baseline",), (1,)),
        ("intervention_own_pairs", items, ("intervention",), (1,)),
        ("baseline_four_cell_set", four, ("baseline",), (1,)),
        ("intervention_four_cell_set", four, ("intervention",), (1,)),
        ("change_four_cell", items, WHENS, (-1, 1)),
    ):
        checks.same(
            f"{label}: contrast {name}", contrast(group, whens, signs), published["contrast"][name]
        )
    c = published["contrast"]
    checks(
        f"{label}: change equals after minus before on the common four-cell set only",
        c["change_four_cell"]["complete"] == len(four)
        and math.isclose(
            c["change_four_cell"]["estimate"],
            c["intervention_four_cell_set"]["estimate"] - c["baseline_four_cell_set"]["estimate"],
            abs_tol=1e-12,
        ),
    )


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--closure", type=Path, default=OUT / "closure")
    args = parser.parse_args(argv)
    checks = Checks()
    data = inputs(checks)
    stats = load(args.closure / "results/statistics.json")
    rows = {
        (r["item_id"], r["representation"]): r
        for r in table(args.closure / "integrated/intervention_stage_b_integrated_610.csv")
    }
    checks(
        "integrated rows equal the independent join",
        set(rows) == set(data)
        and all(
            (
                rows[k]["baseline_status"],
                rows[k]["intervention_status"],
                rows[k]["context_changed"],
                rows[k]["paper_id"],
            )
            == (v["baseline"], v["intervention"], str(v["changed"]), v["paper"])
            for k, v in data.items()
        ),
    )
    excluded = load(
        D / f"{L.MECHANISM}/closure/source_inconsistency/item_exclusion_definition.json"
    )["excluded_item_id"]
    kept = {k: v for k, v in data.items() if k[0] != excluded}
    checks("exclusion removes two observations", len(data) - len(kept) == 2)

    stage = {
        r["case_id"]: r["earliest_verified_failure_stage"]
        for r in table(D / f"{L.MECHANISM}/frozen/mechanism_all_73_approved.csv")
    }
    cases = {
        (r["item_id"], r["representation"]): r["case_id"]
        for r in table(D / f"{L.MECHANISM}/integrated/mechanism_integrated_73.csv")
    }
    checks(
        "the 73 mechanism cases are the baseline not-delivered set",
        set(cases) == {k for k, v in data.items() if v["baseline"] == "not_delivered"}
        and sorted(cases.values()) == sorted(stage),
    )
    index = {k for k, c in cases.items() if stage[c] == "index"}
    checks("62 index failures", len(index) == 62)

    units = defaultdict(set)
    for r in table(D / f"{L.MECHANISM}/units/excluded_unit_references.csv"):
        if r["unit_kind"] == "paragraph":
            units[r["case_id"]].add((r["representation"], r["unit_id"]))
    contributed = {}
    for rep in REPS:
        for line in (OUT / f"intervention/new_chunks_{rep}.jsonl").read_text().split("\n"):
            if line:
                value = json.loads(line)
                contributed[value["chunk_id"]] = {
                    (rep, c["node_id"])
                    for c in value["chunk"]["contributors"]
                    if c["usage"] != "repeated_context"
                }
    after = {
        (r["item_id"], r["representation"]): r
        for r in load(OUT / "intervention/contexts.json")["records"]
    }

    residual = {
        (r["representation"], r["unit_id"]) for r in table(OUT / "tables/residual_sentences.csv")
    }
    indexed = set().union(*contributed.values())

    for label, population in (("primary", data), ("excluding_source_inconsistent_item", kept)):
        published = stats[label]
        recompute(population, published, checks, label)
        for rep in (*REPS, "ALL"):
            group = [k for k in index if k in population and rep in (k[1], "ALL")]
            count = Counter(population[k]["intervention"] for k in group)
            mine = {
                "cases": len(group),
                **{s: count[s] for s in (*VALUE, "unresolved")},
                "context_unchanged": sum(not population[k]["changed"] for k in group),
                "publications": len({population[k]["paper"] for k in group}),
            }
            (theirs,) = [
                r for r in published["index_failures"]["summary"] if r["representation"] == rep
            ]
            checks.same(f"{label}: index failures {rep}", mine, theirs)
            # cited-paragraph path, derived from chunk contributors instead of the fragment table
            for name, field in (
                ("any_cited_text_indexed", None),
                ("cited_fragment_in_top20", "candidate_chunk_ids"),
                ("cited_fragment_in_context", "included_chunk_ids"),
            ):
                chosen = [
                    k
                    for k in group
                    if any(
                        contributed[c] & units[cases[k]]
                        for c in (contributed if field is None else after[k][field])
                        if c in contributed
                    )
                ]
                count = Counter(population[k]["intervention"] for k in chosen)
                (theirs,) = [
                    r
                    for r in published["index_failures"]["recovery_path"]
                    if (r["representation"], r["group"]) == (rep, name)
                ]
                checks.same(
                    f"{label}: recovery path {rep} {name}",
                    {"n": len(chosen), **{s: count[s] for s in (*VALUE, "unresolved")}},
                    theirs,
                )
            kinds = {
                k: (
                    "all_cited_fully_indexed"
                    if not units[cases[k]] & residual
                    else "no_cited_text_indexed"
                    if not units[cases[k]] & indexed
                    else "cited_text_partly_indexed"
                )
                for k in group
            }
            absent = [
                k
                for k in group
                if not any(
                    contributed.get(c, set()) & units[cases[k]]
                    for c in after[k]["included_chunk_ids"]
                )
            ]
            for name, chosen in [
                (n, [k for k in group if kinds[k] == n])
                for n in (
                    "all_cited_fully_indexed",
                    "cited_text_partly_indexed",
                    "no_cited_text_indexed",
                )
            ] + [("no_cited_fragment_in_context", absent)]:
                count = Counter(population[k]["intervention"] for k in chosen)
                (theirs,) = [
                    r
                    for r in published["index_failures"]["recovery_path"]
                    if (r["representation"], r["group"]) == (rep, name)
                ]
                checks.same(
                    f"{label}: recovery path {rep} {name}",
                    {"n": len(chosen), **{s: count[s] for s in (*VALUE, "unresolved")}},
                    theirs,
                )

    report = {
        "all_pass": not checks.failed,
        "checks": len(checks.log),
        "values_compared": checks.compared,
        "failed": checks.failed,
        "log": checks.log,
        "statistics_sha256": hashlib.sha256(
            (args.closure / "results/statistics.json").read_bytes()
        ).hexdigest(),
    }
    path = args.closure / "validation/independent_verification.json"
    with open(path, "x") as handle:
        json.dump(report, handle, indent=1)
    print(
        json.dumps(
            {k: report[k] for k in ("all_pass", "checks", "values_compared", "failed")}, indent=1
        )
    )
    if checks.failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
