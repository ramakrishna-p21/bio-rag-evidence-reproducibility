"""Splitting intervention, exploratory evidence delivery. Integration and analysis.

    gate       re-verify the 445 stored judgments against the approved files with the official
               validator, and write the masked cross-batch screening candidates (no comparison
               with baseline outcomes)
    integrate  610 question x representation rows, baseline and intervention kept side by side,
               every reused label checked against the identity rules
    analyse    the frozen analysis plan (evaluation/ANALYSIS_PLAN.md), nothing added
    diagnose   added descriptive text-presence check on differing labels; changes nothing

No judgment is made or changed here. Outputs are write-once under D/<splitting>/closure.
"""

import argparse
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import deferred_correctness as dc
import locations as L
import reformulation_study
import splitting_delivery_ingest as ingest
import splitting_intervention
from oversized_unit_census import csv_text

from biorag_repro.core.hashing import sha256_bytes, sha256_file

OUT = splitting_intervention.DATA / f"{L.SPLITTING}"
CLOSURE = OUT / "closure"
P13 = splitting_intervention.DATA / f"{L.MECHANISM}"
EXCLUSION = P13 / "closure/source_inconsistency/item_exclusion_definition.json"
MECHANISM = P13 / "integrated/mechanism_integrated_73.csv"
UNIT_REFS = P13 / "units/excluded_unit_references.csv"
JUDGMENTS = splitting_intervention.STAGE_A / "evaluation/stage_b/stage_b_judgment"
REPS = splitting_intervention.REPS
J, P = "JATS", "PDF_DOCLING"
STATUSES = ingest.STATUSES
SCOPE = "exploratory post hoc intervention: evidence delivery only"
FINGERPRINTS = {
    ingest.AMENDMENT: "dc7db3507e210fcb9dedb67c9d160574acd1b82c8b2407e4e64aff49f082d865",
    "evaluation/ANALYSIS_PLAN.md": "94e18db5689b9504bf7f65276155b73948b14e1d2fa40e50f8de66b2048735ce",
    "stage_b_ingest/coordinated_v1/approval_record.json": "dfeee65cec5454122a763df49bcb4048915fb5991494d3f35dc6fb8a70e29f51",
    "stage_b_ingest/coordinated_v1/validation_receipt.json": "438f92c1a66be19958101996968ee8972ab6c5329dbed5e0d0ee76e397579f91",
    "stage_b_ingest/coordinated_v1/persisted_verification.json": "078cc6a0325cf95f2ff2ccbb3f389182f987e5c3031701591404371b0a71d602",
    "stage_b_ingest/coordinated_v1/SHA256SUMS": "31e5e49685948c868d9a1ec65f431c802ce9f9cf132aaf6437e5ccf81c1fd3e2",
}


# ---- estimation -------------------------------------------------------------------------------
# A label is 1 (delivered), 0 (not delivered) or a string naming one unknown. Two slots holding
# the same name are the same unknown.


def encode(status: str, unknown: str):
    return {"delivered": 1, "not_delivered": 0, "unresolved": unknown}[status]


def extremes(values: list, coefficients: list) -> tuple[int, int]:
    """Smallest and largest value of sum(c * v) over every assignment of the unknowns."""
    known, unknown = 0, defaultdict(int)
    for v, c in zip(values, coefficients, strict=True):
        if isinstance(v, str):
            unknown[v] += c
        else:
            known += c * v
    return (
        known + sum(min(0, c) for c in unknown.values()),
        known + sum(max(0, c) for c in unknown.values()),
    )


def estimate(rows: list, coefficients: list) -> dict:
    """rows: (publication, [labels]). Complete cases for the estimate; bounds over all rows,
    constrained (shared names are one unknown) and unconstrained (every slot its own)."""
    complete: dict[str, list] = defaultdict(list)
    limits: dict[str, list] = defaultdict(list)
    free: dict[str, list] = defaultdict(list)
    for n, (paper, values) in enumerate(rows):
        limits[paper].append(extremes(values, coefficients))
        apart = [f"{n}/{s}" if isinstance(v, str) else v for s, v in enumerate(values)]
        free[paper].append(extremes(apart, coefficients))
        if not any(isinstance(v, str) for v in values):
            complete[paper].append(sum(c * v for c, v in zip(coefficients, values)))
    flat = [x for v in complete.values() for x in v]

    def mean(groups, side):
        every = [x[side] for g in groups.values() for x in g]
        return sum(every) / len(every)

    def paper_mean(groups, side):
        return sum(sum(x[side] for x in g) / len(g) for g in groups.values()) / len(groups)

    out = {
        "planned": len(rows),
        "planned_publications": len(limits),
        "complete": len(flat),
        "publications": len(complete),
        "estimate": sum(flat) / len(flat) if flat else None,
        "publication_weighted": (
            sum(sum(v) / len(v) for v in complete.values()) / len(complete) if complete else None
        ),
        "bound_low": mean(limits, 0),
        "bound_high": mean(limits, 1),
        "unconstrained_bound_low": mean(free, 0),
        "unconstrained_bound_high": mean(free, 1),
        "pw_bound_low": paper_mean(limits, 0),
        "pw_bound_high": paper_mean(limits, 1),
    }
    out["ci_low"], out["ci_high"] = dc.boot(complete, "item") if flat else (None, None)
    out["pw_ci_low"], out["pw_ci_high"] = dc.boot(complete, "publication") if flat else (None, None)
    return out


def label(row: dict, when: str):
    shared = row["context_changed"] == "False"
    name = f"{row['item_id']}/{row['representation']}/{'shared' if shared else when}"
    return encode(row[f"{when}_status"], name)


def pairs(rows: list) -> list[tuple]:
    """(publication, JATS row, PDF row) per question, in question order."""
    by = {(r["item_id"], r["representation"]): r for r in rows}
    return [
        (by[i, J]["paper_id"], by[i, J], by[i, P]) for i in sorted({r["item_id"] for r in rows})
    ]


def transition(before: str, after: str) -> str:
    if "unresolved" in (before, after):
        return "unresolved_transition"
    return {
        ("delivered", "delivered"): "delivered_both",
        ("not_delivered", "not_delivered"): "not_delivered_both",
        ("not_delivered", "delivered"): "recovered",
        ("delivered", "not_delivered"): "new_failure",
    }[before, after]


KINDS = (
    "delivered_both",
    "not_delivered_both",
    "recovered",
    "new_failure",
    "unresolved_transition",
)
CHANGE_TYPES = ("new_fragment_included", "changed_without_new_fragment", "unchanged")


def counts_of(rows: list, when: str) -> dict:
    c = Counter(r[f"{when}_status"] for r in rows)
    return {s: c[s] for s in STATUSES}


def table3(rows: list) -> dict:
    c = Counter((r["baseline_status"], r["intervention_status"]) for r in rows)
    return {b: {a: c[b, a] for a in STATUSES} for b in STATUSES}


def core(rows: list) -> dict:
    """Estimands 1-4, rates and transitions on one population."""
    out: dict = {
        "questions": len({r["item_id"] for r in rows}),
        "observations": len(rows),
        "publications": len({r["paper_id"] for r in rows}),
        "rates": [],
        "within": [],
        "transitions": [],
        "change_type": [],
    }
    for rep in REPS:
        mine = [r for r in rows if r["representation"] == rep]
        paired = [
            r for r in mine if "unresolved" not in (r["baseline_status"], r["intervention_status"])
        ]
        for population, group in (("marginal_evaluable", mine), ("paired_complete", paired)):
            for when in ("baseline", "intervention"):
                e = estimate([(r["paper_id"], [label(r, when)]) for r in group], [1])
                out["rates"].append(
                    {
                        "representation": rep,
                        "population": population,
                        "when": when,
                        **counts_of(group, when),
                        **e,
                    }
                )
        effect = estimate(
            [(r["paper_id"], [label(r, "baseline"), label(r, "intervention")]) for r in mine],
            [-1, 1],
        )
        out["within"].append(
            {
                "representation": rep,
                **effect,
                "unresolved_baseline": counts_of(mine, "baseline")["unresolved"],
                "unresolved_intervention": counts_of(mine, "intervention")["unresolved"],
            }
        )
        for subset, group in (
            ("all", mine),
            ("context_changed", [r for r in mine if r["context_changed"] == "True"]),
            ("context_unchanged", [r for r in mine if r["context_changed"] == "False"]),
        ):
            c = Counter(transition(r["baseline_status"], r["intervention_status"]) for r in group)
            out["transitions"].append(
                {
                    "representation": rep,
                    "subset": subset,
                    "n": len(group),
                    **{k: c[k] for k in KINDS},
                    "table": table3(group),
                }
            )
        for kind in CHANGE_TYPES:
            group = [r for r in mine if r["change_type"] == kind]
            c = Counter(transition(r["baseline_status"], r["intervention_status"]) for r in group)
            out["change_type"].append(
                {
                    "representation": rep,
                    "change_type": kind,
                    "n": len(group),
                    **{f"baseline_{k}": v for k, v in counts_of(group, "baseline").items()},
                    **{f"intervention_{k}": v for k, v in counts_of(group, "intervention").items()},
                    **{k: c[k] for k in KINDS},
                }
            )

    questions = pairs(rows)

    def contrast(group, whens, coefficients):
        data = [(paper, [label(r, w) for w in whens for r in (a, b)]) for paper, a, b in group]
        missing = {
            f"unresolved_{rep}_{w}": sum(
                (a if rep == J else b)[f"{w}_status"] == "unresolved" for _, a, b in group
            )
            for w in whens
            for rep in REPS
        }
        return {**estimate(data, coefficients), **missing}

    four = [
        q
        for q in questions
        if all(
            r[f"{w}_status"] != "unresolved" for r in q[1:] for w in ("baseline", "intervention")
        )
    ]
    both = ("baseline", "intervention")
    out["contrast"] = {
        "baseline_own_pairs": contrast(questions, ("baseline",), [1, -1]),
        "intervention_own_pairs": contrast(questions, ("intervention",), [1, -1]),
        "baseline_four_cell_set": contrast(four, ("baseline",), [1, -1]),
        "intervention_four_cell_set": contrast(four, ("intervention",), [1, -1]),
        "change_four_cell": contrast(questions, both, [-1, 1, 1, -1]),
    }
    discordance = []
    for name, whens, group in (
        ("baseline", "baseline", questions),
        ("intervention", "intervention", questions),
    ):
        c = Counter((a[f"{whens}_status"], b[f"{whens}_status"]) for _, a, b in group)
        discordance.append(
            {"when": name, **{f"JATS_{x}__PDF_{y}": c[x, y] for x in STATUSES for y in STATUSES}}
        )
    out["representation_cross_table"] = discordance
    return out


def index_failures(rows: list) -> dict:
    cases = [r for r in rows if r["index_failure_case"]]
    summary = []
    for rep in (*REPS, "ALL"):
        g = [r for r in cases if rep in (r["representation"], "ALL")]
        c = Counter(r["intervention_status"] for r in g)
        summary.append(
            {
                "representation": rep,
                "cases": len(g),
                **{s: c[s] for s in STATUSES},
                "context_unchanged": sum(r["context_changed"] == "False" for r in g),
                "publications": len({r["paper_id"] for r in g}),
            }
        )
    return {"summary": summary}


# ---- gate -------------------------------------------------------------------------------------


def authorities(out: Path, checks: list) -> None:
    for name, digest in FINGERPRINTS.items():
        ingest.require(checks, f"authority {name}", sha256_file(out / name) == digest)
    for folder, listing in (
        (out, "SHA256SUMS"),
        (out / "stage_b_ingest/coordinated_v1", "SHA256SUMS"),
        (out / "authorization", "SHA256SUMS.final"),
        (out / "design", "DESIGN_FREEZE.sha256"),
    ):
        for line in (folder / listing).read_text().splitlines():
            digest, name = line.split(maxsplit=1)
            if sha256_file(folder / name) != digest:
                ingest.require(checks, f"manifest {folder.name}/{name}", False)
        ingest.require(checks, f"manifest {folder.name}/{listing} matches", True)


def approved_files(out: Path) -> dict[str, tuple[Path, list]]:
    folder = out / "stage_b_ingest/coordinated_v1/preserved/handoff/approved_for_ingestion"
    approval = json.loads((out / "stage_b_ingest/coordinated_v1/approval_record.json").read_bytes())
    found = {}
    for batch, entry in approval["batches"].items():
        (path,) = [p for p in folder.glob(f"{batch}_*.json")]
        if sha256_file(path) != entry["approved_sha256"]:
            raise SystemExit(f"{batch}: approved file differs from the approval record")
        found[batch] = (path, json.loads(path.read_bytes()))
    return dict(sorted(found.items()))


def stored_judgments(out: Path) -> dict[str, tuple[str, dict, str]]:
    """handle -> (batch, judgment, sha256 of the stored line)."""
    root = out / "stage_b_ingest/coordinated_v1/records_DO_NOT_UPLOAD"
    found = {}
    for batch in ingest.BATCHES:
        for line in (root / batch / "judgments.jsonl").read_text(encoding="utf-8").split("\n"):
            if line:
                value = json.loads(line)
                if value["handle"] in found:
                    raise SystemExit(f"duplicate stored handle {value['handle']}")
                found[value["handle"]] = (batch, value["judgment"], sha256_bytes(line.encode()))
    return found


def normal(text: str) -> str:
    text = unicodedata.normalize("NFKC", re.sub(r"<[^>]*>", "", text))
    return re.sub(r"[^0-9a-z]", "", text.lower())


def candidates(queue: dict, decisions: dict) -> list[dict]:
    """Mechanical candidates for inspection. A match establishes nothing scientific."""
    by_question = defaultdict(list)
    for handle, entry in queue.items():
        by_question[entry["question"]].append(handle)
    found = []
    for handles in by_question.values():
        statuses = {decisions[h]["status"] for h in handles}
        if len(statuses) > 1:
            for h in handles:
                if decisions[h]["status"] == "delivered":
                    continue
                for other in handles:
                    if decisions[other]["status"] != "delivered":
                        continue
                    here = normal(" ".join(c["text"] for c in queue[h]["chunks"]))
                    quotes = [normal(c["quote"]) for c in decisions[other]["citations"]]
                    found.append(
                        {
                            "kind": "same_question_different_status",
                            "handles": f"{h} {other}",
                            "detail": f"{sum(q in here for q in quotes)}/{len(quotes)} counterpart quotes present",
                        }
                    )
    components = defaultdict(set)
    for handle, entry in queue.items():
        for s in entry["evidence_sets"]:
            for c in s:
                components[normal(c["text"])].add(handle)
    for text, handles in sorted(components.items()):
        if (
            len({queue[h]["question"] for h in handles}) > 1
            and len({decisions[h]["status"] for h in handles}) > 1
        ):
            found.append(
                {
                    "kind": "shared_component_text_different_status",
                    "handles": " ".join(sorted(handles)),
                    "detail": text,
                }
            )
    for handle, d in sorted(decisions.items()):
        if d["status"] != "delivered":
            found.append(
                {
                    "kind": "not_delivered_or_unresolved",
                    "handles": handle,
                    "detail": f"{d['status']} {d['reason'] or ''}".strip(),
                }
            )
    return found


def gate(args) -> None:
    from biorag_repro.evaluation.stage_a import final_test_scope

    checks: list = []
    out = args.out
    authorities(out, checks)
    files = approved_files(out)
    rows = [r for _, (_, batch) in files.items() for r in batch]
    queue = {}
    for batch in files:
        _, entries, _template = ingest.authorized_batch(out, batch, checks)
        ingest.require(
            checks,
            f"{batch}: approved handles equal the frozen queue",
            [r["handle"] for r in files[batch][1]] == [e["handle"] for e in entries],
        )
        queue.update({e["handle"]: e for e in entries})
    ingest.require(
        checks,
        "445 unique handles I0001-I0445",
        [r["handle"] for r in rows] == [f"I{n:04d}" for n in range(1, 446)],
    )
    handoff = out / "stage_b_ingest/coordinated_v1/preserved/handoff"
    for old in sorted((handoff / "historical").iterdir()):
        batch = old.name[:8]
        ingest.corrections(
            json.loads(old.read_bytes()),
            files[batch][1],
            ingest.private()["corrected"][batch],
            checks,
            f"superseded {batch}",
        )
    for batch, handles in ingest.private()["corrected"].items():
        (original,) = [p for p in (handoff / "proposals").glob(f"{batch}_proposed_decisions.json")]
        ingest.corrections(
            json.loads(original.read_bytes()),
            files[batch][1],
            handles,
            checks,
            f"original proposal {batch}",
        )
    stored = stored_judgments(out)
    ingest.require(checks, "stored handle coverage", list(stored) == [r["handle"] for r in rows])
    record = json.loads((out / ingest.RECORD).read_bytes())
    with final_test_scope():
        inputs = ingest.intervention_inputs(out, [r["handle"] for r in rows])
        judged = ingest.require_valid(
            rows,
            ingest.validate_records(
                rows, [queue[r["handle"]] for r in rows], inputs, record["approved_by"]
            ),
            checks,
            "all batches: ",
        )
    for j in judged:
        if j["judgment"] != stored[j["handle"]][1]:
            ingest.require(
                checks, f"stored {j['handle']} equals the revalidated approved record", False
            )
    ingest.require(checks, "445 stored judgments equal the revalidated approved records", True)
    decisions = {r["handle"]: r for r in rows}
    found = candidates(queue, decisions)
    counts = Counter(r["status"] for r in rows)
    reformulation_study.write_new(args.closure / "gate/screening_candidates.csv", csv_text(found))
    reformulation_study.write_new(
        args.closure / "gate/record_verification.json",
        reformulation_study.dump(
            {
                "all_pass": True,
                "checks": checks,
                "counts": {s: counts[s] for s in STATUSES},
                "candidates": dict(Counter(c["kind"] for c in found)),
                "flags_recorded": sum(bool(r["flags"] or r["conflict_citations"]) for r in rows),
            }
        ),
    )
    print(len(checks), "checks passed", dict(Counter(c["kind"] for c in found)))


# ---- integration ------------------------------------------------------------------------------


def integrate(args) -> None:
    from biorag_repro.core.storage import read_project_json
    from biorag_repro.retrieval.models import ContextRecord

    checks: list = []
    out = args.out
    authorities(out, checks)
    corpus = splitting_intervention.Corpus()
    _, models = splitting_intervention.items()
    original = {(r["item_id"], r["condition"]): r for r in corpus.records}
    after = {
        (r["item_id"], r["representation"]): r
        for r in json.loads((out / "intervention/contexts.json").read_bytes())["records"]
    }
    new_records = {
        (r["item_id"], r["representation"]): r["context_record"]
        for r in splitting_intervention.read_jsonl(out / "intervention/context_records.jsonl")
    }
    table = {
        (r["item_id"], r["condition"]): r
        for r in reformulation_study.read_csv(splitting_intervention.TABLE)
        if r["matrix_arm"] == "confirmatory" and r["repeat_index"] == "1"
    }
    keys = out / "stage_b_key_unmasked_DO_NOT_UPLOAD"
    inventory = {
        (r["item_id"], r["representation"]): r
        for r in reformulation_study.read_csv(keys / "reuse_inventory.csv")
    }
    mapping = {r["handle"]: r for r in reformulation_study.read_csv(keys / "mapping.csv")}
    stored = stored_judgments(out)
    approval = json.loads((out / "stage_b_ingest/coordinated_v1/approval_record.json").read_bytes())
    changes = {
        (r["item_id"], r["representation"]): r
        for r in reformulation_study.read_csv(out / "tables/context_changes.csv")
    }
    mechanism = {
        (r["item_id"], r["representation"]): r for r in reformulation_study.read_csv(MECHANISM)
    }
    exclusion = json.loads(EXCLUSION.read_bytes())["excluded_item_id"]
    keyset = set(original)
    ingest.require(
        checks,
        "610 combinations in every source",
        len(keyset) == 610
        and all(set(x) == keyset for x in (after, new_records, table, inventory, changes)),
    )
    ingest.require(
        checks,
        "305 questions, both representations, 39 publications",
        len({i for i, _ in keyset}) == 305
        and {c for _, c in keyset} == set(REPS)
        and len({r["paper_id"] for r in original.values()}) == 39,
    )

    rows, used, problems = [], [], []
    for key in sorted(keyset):
        item_id, rep = key
        o, a, t, inv = original[key], after[key], table[key], inventory[key]
        o_record, _ = splitting_intervention.retained(o)
        path = JUDGMENTS / f"{t['stage_b_artifact']}.json"
        published = json.loads(path.read_bytes())
        ref = published["context"]
        before = read_project_json(
            splitting_intervention.PUBLISHED / ref["logical_ref"], ref["sha256"], ContextRecord
        )
        item_sha = splitting_intervention.item_digest(models[item_id])

        def need(name, ok):
            if not ok:
                problems.append(f"{item_id}/{rep}: {name}")  # noqa: B023

        need(
            "published judgment identity",
            published["item_id"] == item_id
            and published["representation"] == rep
            and published["paper_id"] == o["paper_id"]
            and published["status"] == t["stage_b_status"]
            and published["rules"] == "v2",
        )
        need("frozen reference", published["item_sha256"] == item_sha == t["item_sha256"])
        need("Stage A", published["stage_a"]["artifact_id"] == t["stage_a_artifact"])
        need(
            "baseline context",
            before.exact_context == o["context"]
            and before.included_chunk_ids == o_record.included_chunk_ids
            and ref["artifact_id"] == t["context_artifact"]
            and before.representation == rep,
        )
        need(
            "intervention identity",
            a["paper_id"] == o["paper_id"]
            and sha256_bytes(a["context"].encode()) == a["context_sha256"],
        )
        text_sha = sha256_bytes(a["context"].encode())
        before_key = reformulation_study.evidence_key(
            item_id, rep, before.included_chunk_ids, sha256_bytes(before.exact_context.encode())
        )
        after_key = reformulation_study.evidence_key(
            item_id, rep, a["included_chunk_ids"], text_sha
        )
        record = ContextRecord.model_validate(new_records[key])
        need(
            "intervention context record",
            record.exact_context == a["context"]
            and record.included_chunk_ids == a["included_chunk_ids"],
        )
        changed = not (
            a["context"] == before.exact_context
            and a["included_chunk_ids"] == before.included_chunk_ids
        )
        need(
            "changed flag",
            inv["context_changed"] == str(changed) == changes[key]["context_changed"],
        )
        need(
            "inventory key",
            inv["stage_b_key"] == after_key
            and inv["original_stage_b_status"] == t["stage_b_status"],
        )
        row = {
            "item_id": item_id,
            "paper_id": o["paper_id"],
            "representation": rep,
            "answer_class": t["answer_class"],
            "item_sha256": item_sha,
            "context_changed": str(changed),
            "change_type": (
                "unchanged"
                if not changed
                else "new_fragment_included"
                if int(changes[key]["new_fragments_included"])
                else "changed_without_new_fragment"
            ),
            "new_fragments_included": changes[key]["new_fragments_included"],
            "original_chunks_removed": changes[key]["original_chunks_removed"],
            "original_chunks_added": changes[key]["original_chunks_added"],
            "stage_a_artifact": t["stage_a_artifact"],
            "baseline_status": t["stage_b_status"],
            "baseline_observation_key": t["observation_key"],
            "baseline_stage_b_artifact": t["stage_b_artifact"],
            "baseline_judgment_file_sha256": sha256_file(path),
            "baseline_context_artifact": t["context_artifact"],
            "baseline_context_sha256": sha256_bytes(before.exact_context.encode()),
            "baseline_stage_b_key": before_key,
            "baseline_basis": published["basis"],
            "baseline_judged_utc": published["at_utc"],
            "intervention_context_sha256": text_sha,
            "intervention_stage_b_key": after_key,
        }
        if changed:
            handle = inv["handle"]
            need("new review category", inv["category"] == "new_review" and handle in stored)
            batch, judgment, line_sha = stored[handle]
            m = mapping[handle]
            need(
                "handle mapping",
                (m["item_id"], m["representation"], m["paper_id"]) == (*key, o["paper_id"])
                and m["stage_b_key"] == after_key
                and m["context_sha256"] == text_sha,
            )
            need(
                "new judgment identity",
                judgment["item_id"] == item_id
                and judgment["representation"] == rep
                and judgment["paper_id"] == o["paper_id"]
                and judgment["item_sha256"] == item_sha
                and judgment["rules"] == "v2",
            )
            need(
                "new judgment Stage A", judgment["stage_a"]["artifact_id"] == t["stage_a_artifact"]
            )
            expected = splitting_intervention.record_ref(record).model_dump(mode="json")
            need("new judgment context", judgment["context"] == expected)
            used.append(handle)
            row |= {
                "intervention_status": judgment["status"],
                "label_source": "new_review",
                "intervention_handle": handle,
                "intervention_batch": batch,
                "intervention_judgment_ref": f"stage_b_ingest/coordinated_v1/records_DO_NOT_UPLOAD/{batch}/judgments.jsonl#{handle}",
                "intervention_judgment_sha256": line_sha,
                "intervention_context_artifact": judgment["context"]["artifact_id"],
                "intervention_judged_utc": judgment["at_utc"],
                "approved_file_sha256": approval["batches"][batch]["approved_sha256"],
            }
        else:
            need(
                "exact reuse key",
                inv["category"] == "unchanged_exact_reuse"
                and before_key == after_key
                and inv["reused_status"] == published["status"]
                and not inv["handle"]
                and "confirmatory_exact" in inv["reuse_sources"].split(),
            )
            need(
                "exact reuse chunk identities",
                a["included_chunk_ids"] == before.included_chunk_ids
                and a["context"].encode() == before.exact_context.encode(),
            )
            row |= {
                "intervention_status": published["status"],
                "label_source": "reused_identical_context",
                "intervention_handle": "",
                "intervention_batch": "",
                "intervention_judgment_ref": f"published stage_b_judgment/{t['stage_b_artifact']}",
                "intervention_judgment_sha256": sha256_file(path),
                "intervention_context_artifact": t["context_artifact"],
                "intervention_judged_utc": published["at_utc"],
                "approved_file_sha256": "",
            }
        case = mechanism.get(key)
        row["baseline_failure_stage"] = case["earliest_verified_failure_stage"] if case else ""
        row["index_failure_case"] = (
            case["case_id"] if case and case["earliest_verified_failure_stage"] == "index" else ""
        )
        row["source_inconsistent_item"] = str(item_id == exclusion)
        rows.append(row)

    ingest.require(
        checks,
        "identity, reference, Stage A, context and reuse rules on all 610 rows",
        not problems,
        "; ".join(problems[:10]),
    )
    ingest.require(
        checks,
        "each of the 445 handles used exactly once",
        sorted(used) == sorted(stored) and len(used) == 445,
    )
    source = Counter(r["label_source"] for r in rows)
    ingest.require(
        checks,
        "445 new and 165 reused",
        source == {"new_review": 445, "reused_identical_context": 165},
        str(source),
    )
    new = Counter(r["intervention_status"] for r in rows if r["label_source"] == "new_review")
    ingest.require(
        checks, "new outcomes 424/20/1", [new[s] for s in STATUSES] == [424, 20, 1], str(new)
    )
    reused = Counter(r["intervention_status"] for r in rows if r["label_source"] != "new_review")
    ingest.require(checks, "three reused unresolved labels", reused["unresolved"] == 3)
    ingest.require(
        checks,
        ingest.private()["unresolved"]["integration_label"],
        [
            r["intervention_handle"]
            for r in rows
            if r["label_source"] == "new_review" and r["intervention_status"] == "unresolved"
        ]
        == ingest.private()["unresolved"]["handles"],
    )
    cases = [r for r in rows if r["index_failure_case"]]
    ingest.require(
        checks,
        "62 index failures (48 JATS, 14 PDF_DOCLING), all not delivered at baseline",
        Counter(r["representation"] for r in cases) == {J: 48, P: 14}
        and {r["baseline_status"] for r in cases} == {"not_delivered"},
    )
    ingest.require(
        checks,
        "every confirmed baseline failure has one mechanism case",
        {
            (r["item_id"], r["representation"])
            for r in rows
            if r["baseline_status"] == "not_delivered"
        }
        == set(mechanism),
    )
    ingest.require(
        checks,
        "excluded item present in both representations",
        sum(r["source_inconsistent_item"] == "True" for r in rows) == 2,
    )
    reformulation_study.write_new(
        args.closure / "integrated/intervention_stage_b_integrated_610.csv", csv_text(rows)
    )
    reformulation_study.write_new(args.closure / "integrated/SCHEMA.md", SCHEMA)
    reformulation_study.write_new(
        args.closure / "validation/integration_receipt.json",
        reformulation_study.dump(
            {
                "all_pass": True,
                "checks": checks,
                "label_source": dict(source),
                "new_outcomes": dict(new),
                "reused_outcomes": dict(reused),
            }
        ),
    )
    print(len(checks), "integration checks passed")


SCHEMA = f"""# intervention_stage_b_integrated_610.csv

Scope: {SCOPE}. One row per question x representation (305 x 2). Baseline and intervention values
are separate columns; no published result is replaced.

| column | meaning |
|---|---|
| item_id, paper_id, representation, answer_class, item_sha256 | frozen benchmark identity |
| context_changed | False: exact context bytes and ordered chunk identities equal the baseline |
| change_type | new_fragment_included, changed_without_new_fragment, unchanged |
| new_fragments_included, original_chunks_removed, original_chunks_added | context composition change |
| stage_a_artifact | published Stage A judgment, the same for both conditions |
| baseline_status | published confirmatory repeat-1 Stage B label |
| baseline_observation_key, baseline_stage_b_artifact, baseline_judgment_file_sha256 | baseline provenance |
| baseline_context_artifact, baseline_context_sha256, baseline_stage_b_key, baseline_basis, baseline_judged_utc | baseline context and judgment |
| intervention_status | delivered, not_delivered or unresolved |
| label_source | new_review or reused_identical_context |
| intervention_handle, intervention_batch | masked review identity (new reviews only) |
| intervention_judgment_ref, intervention_judgment_sha256 | stored line (new) or published file (reused) |
| intervention_context_artifact, intervention_context_sha256, intervention_stage_b_key | intervention context |
| intervention_judged_utc | the record's at_utc; an artifact time, not an approval-message time |
| approved_file_sha256 | approved batch file (new reviews only) |
| baseline_failure_stage, index_failure_case | classification of the approved evidence-loss mechanism analysis |
| source_inconsistent_item | the item excluded in the post hoc item-exclusion sensitivity |
"""


# ---- analysis ---------------------------------------------------------------------------------


def recovery_detail(out: Path, rows: list) -> list[dict]:
    """Per diagnosed index failure: what happened to the cited excluded paragraphs, and delivery."""
    paragraphs = {
        (r["representation"], r["unit_id"]): r
        for r in reformulation_study.read_csv(out / "tables/paragraphs.csv")
    }
    fragments = defaultdict(list)
    for r in reformulation_study.read_csv(out / "tables/fragments.csv"):
        fragments[r["representation"], r["unit_id"]].append(r["chunk_id"])
    after = {
        (r["item_id"], r["representation"]): r
        for r in json.loads((out / "intervention/contexts.json").read_bytes())["records"]
    }
    refs = defaultdict(list)
    for r in reformulation_study.read_csv(UNIT_REFS):
        refs[r["case_id"]].append(r)
    found = []
    for row in rows:
        if not row["index_failure_case"]:
            continue
        context = after[row["item_id"], row["representation"]]
        cited = [
            (row["representation"], r["unit_id"])
            for r in refs[row["index_failure_case"]]
            if r["unit_kind"] == "paragraph"
        ]
        if not cited or any(k not in paragraphs for k in cited):
            raise SystemExit(
                f"cited paragraph missing from the split census: {row['index_failure_case']}"
            )
        outcomes = [paragraphs[k]["outcome"] for k in cited]
        mine = {c for k in cited for c in fragments[k]}
        indexed = (
            "all_cited_fully_indexed"
            if set(outcomes) == {"fully_indexed"}
            else "no_cited_text_indexed"
            if not mine
            else "cited_text_partly_indexed"
        )
        found.append(
            {
                "case_id": row["index_failure_case"],
                "item_id": row["item_id"],
                "representation": row["representation"],
                "paper_id": row["paper_id"],
                "cited_excluded_paragraphs": len(cited),
                "paragraph_outcomes": " ".join(outcomes),
                "indexing": indexed,
                "cited_fragment_in_top20": str(bool(mine & set(context["candidate_chunk_ids"]))),
                "cited_fragment_in_context": str(bool(mine & set(context["included_chunk_ids"]))),
                "context_changed": row["context_changed"],
                "intervention_status": row["intervention_status"],
            }
        )
    return found


def recovery_summary(detail: list) -> list[dict]:
    out = []
    for rep in (*REPS, "ALL"):
        g = [d for d in detail if rep in (d["representation"], "ALL")]
        steps = [("cases", g)]
        steps.append(
            ("any_cited_text_indexed", [d for d in g if d["indexing"] != "no_cited_text_indexed"])
        )
        steps.append(
            ("cited_fragment_in_top20", [d for d in g if d["cited_fragment_in_top20"] == "True"])
        )
        steps.append(
            (
                "cited_fragment_in_context",
                [d for d in g if d["cited_fragment_in_context"] == "True"],
            )
        )
        for name, group in steps:
            c = Counter(d["intervention_status"] for d in group)
            out.append(
                {
                    "representation": rep,
                    "group": name,
                    "n": len(group),
                    **{s: c[s] for s in STATUSES},
                }
            )
        for kind in (
            "all_cited_fully_indexed",
            "cited_text_partly_indexed",
            "no_cited_text_indexed",
        ):
            group = [d for d in g if d["indexing"] == kind]
            c = Counter(d["intervention_status"] for d in group)
            out.append(
                {
                    "representation": rep,
                    "group": kind,
                    "n": len(group),
                    **{s: c[s] for s in STATUSES},
                }
            )
        group = [d for d in g if d["cited_fragment_in_context"] != "True"]
        c = Counter(d["intervention_status"] for d in group)
        out.append(
            {
                "representation": rep,
                "group": "no_cited_fragment_in_context",
                "n": len(group),
                **{s: c[s] for s in STATUSES},
            }
        )
    return out


def consistency_listing(out: Path, rows: list) -> list[dict]:
    """Changed contexts whose label differs from the original (analysis plan). Alters nothing."""
    after = {
        (r["item_id"], r["representation"]): r
        for r in json.loads((out / "intervention/contexts.json").read_bytes())["records"]
    }
    found = []
    for r in rows:
        if r["context_changed"] != "True" or r["baseline_status"] == r["intervention_status"]:
            continue
        published = json.loads((JUDGMENTS / f"{r['baseline_stage_b_artifact']}.json").read_bytes())
        quotes = [c["text"] for c in published.get("citations") or []]
        text = after[r["item_id"], r["representation"]]["context"]
        present = sum(q in text for q in quotes)
        found.append(
            {
                "item_id": r["item_id"],
                "representation": r["representation"],
                "paper_id": r["paper_id"],
                "handle": r["intervention_handle"],
                "baseline_status": r["baseline_status"],
                "intervention_status": r["intervention_status"],
                "change_type": r["change_type"],
                "original_cited_quotes": len(quotes),
                "still_present": present,
                "every_original_quote_present": str(bool(quotes) and present == len(quotes))
                if quotes
                else "no_original_citation",
            }
        )
    return found


def analyse(args) -> None:
    checks: list = []
    out = args.out
    authorities(out, checks)
    path = args.closure / "integrated/intervention_stage_b_integrated_610.csv"
    rows = reformulation_study.read_csv(path)
    definition = json.loads(EXCLUSION.read_bytes())
    kept = [r for r in rows if r["item_id"] != definition["excluded_item_id"]]
    ingest.require(
        checks, "exclusion removes one question, two observations", len(rows) - len(kept) == 2
    )
    detail = recovery_detail(out, rows)
    results = {}
    for name, population in (("primary", rows), ("excluding_source_inconsistent_item", kept)):
        value = core(population)
        value["index_failures"] = index_failures(population)
        ids = {(r["item_id"], r["representation"]) for r in population}
        value["index_failures"]["recovery_path"] = recovery_summary(
            [d for d in detail if (d["item_id"], d["representation"]) in ids]
        )
        results[name] = value
    published = results["primary"]["contrast"]["baseline_own_pairs"]
    ingest.require(
        checks,
        "baseline contrast reproduces the published -11.81 pp on 288 pairs",
        published["complete"] == 288 and round(100 * published["estimate"], 2) == -11.81,
    )
    listing = consistency_listing(out, rows)
    excluded = [r for r in rows if r["item_id"] == definition["excluded_item_id"]]
    stats = {
        "scope": SCOPE,
        "settings": {
            "resamples": dc.RESAMPLES,
            "seed": dc.SEED,
            "interval": "whole-publication percentile bootstrap, 95%",
            "bootstrap": "deferred_correctness.boot, publications in sorted order",
            "sign": "within: intervention minus baseline; contrast: JATS minus PDF_DOCLING; change: after contrast minus before contrast",
        },
        "integrated_sha256": sha256_file(path),
        "exclusion": {
            "definition_sha256": sha256_file(EXCLUSION),
            "item_id": definition["excluded_item_id"],
            "observations": [
                {
                    k: r[k]
                    for k in (
                        "representation",
                        "baseline_status",
                        "intervention_status",
                        "context_changed",
                    )
                }
                for r in excluded
            ],
        },
        **results,
        "label_differences_on_changed_contexts": {
            "n": len(listing),
            "by": [
                {
                    "representation": k[0],
                    "baseline": k[1],
                    "intervention": k[2],
                    "every_original_quote_present": k[3],
                    "n": n,
                }
                for k, n in sorted(
                    Counter(
                        (
                            x["representation"],
                            x["baseline_status"],
                            x["intervention_status"],
                            x["every_original_quote_present"],
                        )
                        for x in listing
                    ).items()
                )
            ],
        },
    }
    reformulation_study.write_new(
        args.closure / "results/statistics.json", reformulation_study.dump(stats)
    )
    tables = args.closure / "tables"
    for name, key in (
        ("rates", "rates"),
        ("within_representation_effects", "within"),
        ("transitions", "transitions"),
        ("delivery_by_change_type", "change_type"),
        ("representation_cross_table", "representation_cross_table"),
    ):
        flat = [
            {
                "analysis": a,
                **{k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in r.items()},
            }
            for a, value in results.items()
            for r in value[key]
        ]
        reformulation_study.write_new(tables / f"{name}.csv", csv_text(flat))
    reformulation_study.write_new(
        tables / "representation_contrasts.csv",
        csv_text(
            [
                {"analysis": a, "contrast": k, **{c: v.get(c, "") for c in v}}
                for a, value in results.items()
                for k, v in value["contrast"].items()
                if k == "change_four_cell"
            ]
        ),
    )
    reformulation_study.write_new(
        tables / "representation_contrasts_before_after.csv",
        csv_text(
            [
                {
                    "analysis": a,
                    "contrast": k,
                    **{c: v[c] for c in v if not c.startswith("unresolved_")},
                }
                for a, value in results.items()
                for k, v in value["contrast"].items()
            ]
        ),
    )
    reformulation_study.write_new(
        tables / "index_failures.csv",
        csv_text(
            [
                {"analysis": a, **r}
                for a, value in results.items()
                for r in value["index_failures"]["summary"]
            ]
        ),
    )
    reformulation_study.write_new(
        tables / "index_failure_recovery_path.csv",
        csv_text(
            [
                {"analysis": a, **r}
                for a, value in results.items()
                for r in value["index_failures"]["recovery_path"]
            ]
        ),
    )
    reformulation_study.write_new(tables / "index_failure_cases.csv", csv_text(detail))
    reformulation_study.write_new(
        tables / "label_differences_changed_contexts.csv", csv_text(listing or [{"item_id": ""}])
    )
    reformulation_study.write_new(
        args.closure / "validation/analysis_receipt.json",
        reformulation_study.dump({"all_pass": True, "checks": checks}),
    )
    print(json.dumps(stats["primary"]["contrast"], indent=1))


def quote_support(out: Path, rows: list) -> list[dict]:
    """Added descriptive diagnostic beside the plan's listing: for each changed context whose label
    differs, whether the quotes behind the *delivered* side were also supplied on the other side.
    Presence of text decides nothing and alters no label or estimate."""
    after = {
        (r["item_id"], r["representation"]): r
        for r in json.loads((out / "intervention/contexts.json").read_bytes())["records"]
    }
    original = {
        (r["item_id"], r["condition"]): r["context"]
        for r in splitting_intervention.Corpus().records
    }
    approved = {r["handle"]: r for _, (_, batch) in approved_files(out).items() for r in batch}
    found = []
    for r in rows:
        b, a = r["baseline_status"], r["intervention_status"]
        if r["context_changed"] != "True" or b == a or "delivered" not in (a, b):
            continue
        key = (r["item_id"], r["representation"])
        if a == "delivered":
            cites = [
                (c["set_index"], c["quote"])
                for c in approved[r["intervention_handle"]]["citations"]
            ]
            other = original[key]
        else:
            published = json.loads(
                (JUDGMENTS / f"{r['baseline_stage_b_artifact']}.json").read_bytes()
            )
            cites = [(c["set_index"], c["text"]) for c in published["citations"]]
            other = after[key]["context"]
        full = any(all(q in other for s, q in cites if s == n) for n in {s for s, _ in cites})
        chunks = [chunk_multiset(t) for t in (original[key], after[key]["context"])]
        found.append(
            {
                "item_id": key[0],
                "representation": key[1],
                "handle": r["intervention_handle"],
                "baseline_status": b,
                "intervention_status": a,
                "change_type": r["change_type"],
                "delivered_side": "intervention" if a == "delivered" else "baseline",
                "a_cited_set_fully_present_on_other_side": str(full),
                "same_chunks_only_reordered": str(chunks[0] == chunks[1]),
            }
        )
    return found


def chunk_multiset(text: str) -> list[str]:
    return sorted(re.findall(r"\[evidence\]\n(.*?)\n\[/evidence\]", text, re.DOTALL))


def reordered_only(out: Path, rows: list) -> list[dict]:
    """Added descriptive count: changed contexts holding the same chunk texts in another order."""
    after = {
        (r["item_id"], r["representation"]): r["context"]
        for r in json.loads((out / "intervention/contexts.json").read_bytes())["records"]
    }
    original = {
        (r["item_id"], r["condition"]): r["context"]
        for r in splitting_intervention.Corpus().records
    }
    counts = Counter(
        (r["representation"], r["baseline_status"], r["intervention_status"])
        for r in rows
        if r["context_changed"] == "True"
        and chunk_multiset(original[r["item_id"], r["representation"]])
        == chunk_multiset(after[r["item_id"], r["representation"]])
    )
    return [
        {"representation": k[0], "baseline_status": k[1], "intervention_status": k[2], "n": n}
        for k, n in sorted(counts.items())
    ]


def diagnose(args) -> None:
    rows = reformulation_study.read_csv(
        args.closure / "integrated/intervention_stage_b_integrated_610.csv"
    )
    found = quote_support(args.out, rows)
    reformulation_study.write_new(
        args.closure / "tables/label_difference_quote_support.csv", csv_text(found)
    )
    reformulation_study.write_new(
        args.closure / "tables/reordered_only_contexts.csv",
        csv_text(reordered_only(args.out, rows)),
    )
    counts = Counter(
        (
            x["representation"],
            x["baseline_status"],
            x["intervention_status"],
            x["a_cited_set_fully_present_on_other_side"],
            x["same_chunks_only_reordered"],
        )
        for x in found
    )
    for key, n in sorted(counts.items()):
        print(*key, n)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("gate", "integrate", "analyse", "diagnose"))
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--closure", type=Path, default=CLOSURE)
    args = parser.parse_args(argv)
    {"gate": gate, "integrate": integrate, "analyse": analyse, "diagnose": diagnose}[args.command](
        args
    )


if __name__ == "__main__":
    main()
