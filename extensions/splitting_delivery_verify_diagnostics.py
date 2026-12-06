"""Independent recomputation of the splitting delivery final report's section 8 diagnostics.

Standard library only; nothing from splitting_delivery or the project package. Baseline labels, citations and
contexts come from the 610 published judgment files and the context records they name; new labels
and citations from the approved decision files; chunk identities from the retained context files.
Checks are text presence, chunk identity and counting only: no scientific judgment is made.
Any difference from the sealed tables or from a number stated in section 8 stops the run.

    python3 extensions/splitting_delivery_verify_diagnostics.py --closure SEALED --out DIR
"""

import argparse
import csv
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path


class L:
    """Roots of the private data, repeated here so that this check imports no project module."""

    EXTENSION_DATA = Path(os.environ.get("BIORAG_EXTENSION_DATA", "extension_data"))
    ORIGINAL_DATA = Path(os.environ.get("BIORAG_ORIGINAL_DATA", "original_data"))
    DEFERRED_BATCH = "pass4"
    MECHANISM = "pass13"
    DEFERRED = "pass14"
    SPLITTING = "pass15"


D = L.EXTENSION_DATA / L.SPLITTING
FINAL = L.ORIGINAL_DATA / "evaluation/final_test"
PUBLISHED = FINAL / "stage_b_inputs_seed731902/published"
ORIGINAL = FINAL / "stage_b_inputs_seed731902/contexts.json"
JUDGMENTS = FINAL / "stage_a_published_seed20261124/evaluation/stage_b/stage_b_judgment"
OPEN, CLOSE = "[evidence]\n", "\n[/evidence]"
KNOWN = ("delivered", "not_delivered")


def load(path):
    return json.loads(Path(path).read_bytes())


def table(path):
    with open(path, encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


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


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def chunks(context: str) -> list[str]:
    parts = context.split(OPEN)
    assert parts[0] == "" and all(p.rstrip("\n").endswith(CLOSE) for p in parts[1:])
    return [p.rstrip("\n")[: -len(CLOSE)] for p in parts[1:]]


def inputs(check):
    sealed = {}
    for line in (D / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        sealed[name.removeprefix("./")] = digest
    for name in ("intervention/contexts.json", "stage_b_key_unmasked_DO_NOT_UPLOAD/mapping.csv"):
        check(f"retained input {name}", sha(D / name) == sealed[name])
    original = {
        (r["item_id"], r["condition"]): r
        for r in load(ORIGINAL)["records"]
        if r["matrix_arm"] == "confirmatory"
    }
    after = {
        (r["item_id"], r["representation"]): r
        for r in load(D / "intervention/contexts.json")["records"]
    }
    base = {}
    for path in JUDGMENTS.glob("*.json"):
        if path.name.endswith(".build.json"):
            continue
        j = load(path)
        record = load(PUBLISHED / j["context"]["logical_ref"])
        base[j["item_id"], j["representation"]] = (j, record)
    check(
        "610 combinations in each source",
        len(base) == 610 and set(base) == set(original) == set(after),
    )
    ingest = D / "stage_b_ingest/coordinated_v1"
    decisions = {}
    for batch, entry in load(ingest / "approval_record.json")["batches"].items():
        (path,) = list(
            (ingest / "preserved/handoff/approved_for_ingestion").glob(f"{batch}_*.json")
        )
        check(f"{batch} approved bytes", sha(path) == entry["approved_sha256"])
        decisions.update({r["handle"]: r for r in load(path)})
    handles = {
        (m["item_id"], m["representation"]): m["handle"]
        for m in table(D / "stage_b_key_unmasked_DO_NOT_UPLOAD/mapping.csv")
    }
    data = {}
    for key, (j, record) in base.items():
        new = after[key]
        check.quiet(f"context bytes {key}", record["exact_context"] == original[key]["context"])
        changed = (new["context"], new["included_chunk_ids"]) != (
            record["exact_context"],
            record["included_chunk_ids"],
        )
        check.quiet(f"mapping membership {key}", changed == (key in handles))
        old_text, new_text = chunks(record["exact_context"]), chunks(new["context"])
        check.quiet(
            f"chunk parse {key}",
            len(old_text) == len(record["included_chunk_ids"])
            and len(new_text) == len(new["included_chunk_ids"]),
        )
        by_id = sorted(record["included_chunk_ids"]) == sorted(new["included_chunk_ids"])
        by_text = sorted(old_text) == sorted(new_text)
        check.quiet(f"identity and text multisets agree {key}", by_id == by_text)
        decision = decisions[handles[key]] if changed else None
        data[key] = {
            "changed": changed,
            "handle": handles.get(key, ""),
            "reordered_only": changed and by_id,
            "baseline": j["status"],
            "intervention": decision["status"] if changed else j["status"],
            "old": old_text,
            "new": new_text,
            "published": j,
            "decision": decision,
        }
    check("context bytes, membership, parsing and multisets on all 610", not check.failed)
    return data


class Check:
    def __init__(self):
        self.log, self.failed = [], []

    def __call__(self, name, ok, detail=""):
        self.log.append({"check": name, "pass": bool(ok), "detail": detail})
        if not ok:
            self.failed.append(f"{name} {detail}")

    def quiet(self, name, ok):
        if not ok:
            self(name, False)


def present(citations, text_key, other: list[str]) -> bool:
    """Some cited evidence set has every quote inside a single chunk of the other context."""
    sets = {c["set_index"] for c in citations}
    return any(
        all(any(c[text_key] in chunk for chunk in other) for c in citations if c["set_index"] == s)
        for s in sets
    )


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--closure", type=Path, default=D / "closure")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    check = Check()
    for line in (args.closure / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        check.quiet(f"sealed closure file {name}", sha(args.closure / name) == digest)
    check("sealed closure manifest verifies", not check.failed)
    data = inputs(check)
    changed = {k: v for k, v in data.items() if v["changed"]}
    differing = {k: v for k, v in changed.items() if v["baseline"] != v["intervention"]}

    # the plan's listing: identities and original-quote presence
    sealed = {
        (r["item_id"], r["representation"]): r
        for r in table(args.closure / "tables/label_differences_changed_contexts.csv")
    }
    check(
        "87 changed contexts with a differing label, same identities",
        len(differing) == 87 and set(sealed) == set(differing),
    )
    wrong = []
    for k, v in differing.items():
        quotes = [c["text"] for c in v["published"].get("citations") or []]
        found = sum(any(q in c for c in v["new"]) for q in quotes)
        r = sealed[k]
        flag = str(found == len(quotes)) if quotes else "no_original_citation"
        if (
            r["handle"],
            r["baseline_status"],
            r["intervention_status"],
            int(r["original_cited_quotes"]),
            int(r["still_present"]),
            r["every_original_quote_present"],
        ) != (v["handle"], v["baseline"], v["intervention"], len(quotes), found, flag):
            wrong.append(v["handle"])
    check("listing rows equal", not wrong, " ".join(wrong))

    # quote presence on the other side
    support = {}
    for k, v in differing.items():
        if v["intervention"] == "delivered":
            support[k] = present(v["decision"]["citations"], "quote", v["old"])
        elif v["baseline"] == "delivered":
            support[k] = present(v["published"]["citations"], "text", v["new"])
    sealed = {
        (r["item_id"], r["representation"]): r
        for r in table(args.closure / "tables/label_difference_quote_support.csv")
    }
    wrong = [
        data[k]["handle"]
        for k in set(sealed) & set(support)
        if (
            sealed[k]["handle"],
            sealed[k]["baseline_status"],
            sealed[k]["intervention_status"],
            sealed[k]["a_cited_set_fully_present_on_other_side"],
            sealed[k]["same_chunks_only_reordered"],
        )
        != (
            data[k]["handle"],
            data[k]["baseline"],
            data[k]["intervention"],
            str(support[k]),
            str(data[k]["reordered_only"]),
        )
    ]
    check(
        "quote-support table: same identities and flags",
        set(sealed) == set(support) and not wrong,
        f"{len(support)} rows {' '.join(wrong)}",
    )

    # reordered-only contexts
    reordered = {k: v for k, v in changed.items() if v["reordered_only"]}
    mine = Counter((k[1], v["baseline"], v["intervention"]) for k, v in reordered.items())
    theirs = {
        (r["representation"], r["baseline_status"], r["intervention_status"]): int(r["n"])
        for r in table(args.closure / "tables/reordered_only_contexts.csv")
    }
    check("reordered-only counts equal the sealed table", dict(mine) == theirs)
    differ = [v for v in reordered.values() if v["baseline"] != v["intervention"]]
    check(
        "63 reordered-only, 58 same label, 5 differ (4 baseline unresolved, 1 delivered to not delivered)",
        (len(reordered), len(reordered) - len(differ)) == (63, 58)
        and sum(v["baseline"] == "unresolved" for v in differ) == 4
        and [(v["baseline"], v["intervention"]) for v in differ if v["baseline"] != "unresolved"]
        == [("delivered", "not_delivered")],
    )

    # new failures and the statements made about them
    lost = {
        v["handle"]: v
        for v in changed.values()
        if (v["baseline"], v["intervention"]) == ("delivered", "not_delivered")
    }
    reps = {v["handle"]: k[1] for k, v in changed.items()}
    spec = private("splitting_verify")
    check(
        spec["failures_label"],
        {h: reps[h] for h in lost} == spec["failures"],
    )

    def has(side, pattern):
        return any(re.search(pattern, c, re.IGNORECASE) for c in side)

    for c in spec["checks"]:
        v = lost[c["handle"]]
        old, new = v["old"], v["new"]
        ok = (
            all(has(old, p) for p in c.get("old_has", []))
            and not any(has(old, p) for p in c.get("old_not_has", []))
            and all(has(new, p) for p in c.get("new_has", []))
            and not any(has(new, p) for p in c.get("new_not_has", []))
            and not any(has(old + new, p) for p in c.get("neither_has", []))
        )
        if "missing_components" in c:
            ok &= {
                (m["set_index"], m["component_index"]) for m in v["decision"]["missing_components"]
            } == {tuple(m) for m in c["missing_components"]}
        check(c["label"], ok)
    check(
        spec["reordered_label"],
        [h for h in spec["reordered_handles"] if lost[h]["reordered_only"]]
        == spec["reordered_expected"],
    )

    # formerly unresolved, recoveries
    former = {k: v for k, v in changed.items() if v["baseline"] == "unresolved"}
    outcome = Counter(v["intervention"] for v in former.values())
    check(
        "23 changed baseline-unresolved: 20 delivered, 2 not delivered, 1 unresolved",
        (len(former), outcome["delivered"], outcome["not_delivered"], outcome["unresolved"])
        == (23, 20, 2, 1),
    )
    check(
        "one unresolved among the 445 new judgments",
        len(changed) == 445
        and sum(v["intervention"] == "unresolved" for v in changed.values()) == 1,
    )
    resolved = [k for k, v in former.items() if v["intervention"] == "delivered"]
    supplied = [k for k in resolved if support[k]]
    check(
        "8 of the 20 had a complete newly cited set originally, 3 of them reordered only",
        (len(supplied), sum(data[k]["reordered_only"] for k in supplied)) == (8, 3),
    )
    recovered = [
        k
        for k, v in changed.items()
        if (v["baseline"], v["intervention"]) == ("not_delivered", "delivered")
    ]
    check(
        "none of the 59 recoveries had a complete newly cited set originally",
        len(recovered) == 59 and not any(support[k] for k in recovered),
    )

    # where the 20 resolved cases enter (the corrected sentence)
    other = {"JATS": "PDF_DOCLING", "PDF_DOCLING": "JATS"}
    membership = {
        "resolved_from_unresolved": len(resolved),
        "in_within_representation_paired_complete_cases": sum(
            data[k]["baseline"] in KNOWN and data[k]["intervention"] in KNOWN for k in resolved
        ),
        "in_common_four_cell_set": sum(
            all(data[k[0], r][w] in KNOWN for r in other for w in ("baseline", "intervention"))
            for k in resolved
        ),
        "in_intervention_marginal_rates": sum(data[k]["intervention"] in KNOWN for k in resolved),
        "in_intervention_only_representation_comparison": sum(
            data[k]["intervention"] in KNOWN and data[k[0], other[k[1]]]["intervention"] in KNOWN
            for k in resolved
        ),
        "by_representation_in_intervention_only_comparison": dict(
            Counter(k[1] for k in resolved if data[k[0], other[k[1]]]["intervention"] in KNOWN)
        ),
    }
    check(
        "the 20 are outside within-representation complete cases and the four-cell set, inside intervention marginals",
        membership["in_within_representation_paired_complete_cases"] == 0
        and membership["in_common_four_cell_set"] == 0
        and membership["in_intervention_marginal_rates"] == 20,
    )

    args.out.mkdir(parents=True, exist_ok=True)
    identities = sorted(
        (
            {
                "item_id": k[0],
                "representation": k[1],
                "handle": v["handle"],
                "baseline_status": v["baseline"],
                "intervention_status": v["intervention"],
                "reordered_only": v["reordered_only"],
                "label_differs": k in differing,
                "cited_set_present_on_other_side": support.get(k, ""),
            }
            for k, v in changed.items()
            if k in differing or v["reordered_only"]
        ),
        key=lambda r: r["handle"],
    )
    with open(args.out / "section8_identities.csv", "x", newline="") as handle:
        writer = csv.DictWriter(handle, list(identities[0]))
        writer.writeheader()
        writer.writerows(identities)
    report = {
        "all_pass": not check.failed,
        "checks": len(check.log),
        "failed": check.failed,
        "membership_of_resolved_cases": membership,
        "log": check.log,
        "sealed_closure_manifest_sha256": sha(args.closure / "SHA256SUMS"),
    }
    with open(args.out / "section8_verification.json", "x") as handle:
        json.dump(report, handle, indent=1)
    print(
        json.dumps(
            {
                k: report[k]
                for k in ("all_pass", "checks", "failed", "membership_of_resolved_cases")
            },
            indent=1,
        )
    )
    if check.failed:
        raise SystemExit("DISCREPANCY: stop")


if __name__ == "__main__":
    main()
