"""Splitting intervention, Stage B: ingest researcher-approved batches.

    ingest    validate an approved decision file with the official rules v2 validator, preserve
              the files byte for byte, record the approval and append the ledger entry.
              All or nothing; --dry-run validates and writes nothing.
    coordinated  the same validator over all nine batches with immutable resources loaded once,
              with parity against the one-batch path; publishes all or nothing

No judgment is made, changed or repaired here. Output is batch level only: no representation,
item identity, original label or mapping is printed.
"""

import argparse
import json
import re
import sys
import zipfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import locations as L
import splitting_intervention

from biorag_repro.core.hashing import sha256_bytes, sha256_file

OUT = splitting_intervention.DATA / f"{L.SPLITTING}"
LEDGER = L.DECISION_LEDGER
STAGE_B_REQUEST = splitting_intervention.FINAL / "stage_b_inputs_seed731902/stage_b_request.json"
STATUSES = ("delivered", "not_delivered", "unresolved")
AMENDMENT = "evaluation/INTERVENTION_STAGE_B_AMENDMENT_V1.md"
FORM = "authorization/RESEARCHER_AUTHORIZATION_V1.completed.md"
RECORD = "authorization/intervention_stage_b_authorization_v1.json"
UTC_SHAPE = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ")


class Failed(SystemExit):
    pass


def require(checks: list, name: str, passed: bool, detail: str = "") -> None:
    checks.append({"check": name, "pass": bool(passed), "detail": detail})
    if not passed:
        raise Failed(f"VALIDATION FAILED: {name}" + (f" ({detail})" if detail else ""))


def utc(value: str) -> datetime:
    if not UTC_SHAPE.fullmatch(value or ""):
        raise Failed(f"VALIDATION FAILED: not a UTC timestamp: {value!r}")
    return datetime.fromisoformat(value)


def authorized_batch(out: Path, batch: str, checks: list) -> tuple[dict, list, list]:
    """The finalized authorization, and the frozen queue and template it names."""
    final = out / "authorization"
    for line in (final / "SHA256SUMS.final").read_text().splitlines():
        digest, name = line.split()
        require(checks, f"finalized {name} unchanged", sha256_file(final / name) == digest)
    record = json.loads((out / RECORD).read_bytes())
    require(checks, "authorization approved", record["decision"] == "approved")
    require(
        checks,
        "amendment is the authorized file",
        sha256_file(out / AMENDMENT) == record["amendment_sha256"],
    )
    folder = out / "stage_b_review" / batch
    require(
        checks,
        f"{batch} manifest is the authorized one",
        sha256_file(folder / "MANIFEST.sha256") == record["review_batch_manifest_sha256"][batch],
    )
    for line in (folder / "MANIFEST.sha256").read_text().splitlines():
        digest, name = line.split()
        require(checks, f"{batch}/{name} unchanged", sha256_file(folder / name) == digest)
    queue = json.loads((folder / "queue.json").read_bytes())
    template = json.loads((folder / "decisions_template.json").read_bytes())
    return record, queue, template


def check_shape(
    approved: list,
    proposals: list,
    queue: list,
    template: list,
    expected: dict,
    authorized_utc: str,
    approved_utc: str,
    checks: list,
) -> None:
    handles = [e["handle"] for e in queue]
    require(checks, "template covers the queue", [t["handle"] for t in template] == handles)
    for name, rows in (("approved", approved), ("proposed", proposals)):
        require(
            checks,
            f"{name}: queue handles, same order, once each",
            [r.get("handle") for r in rows] == handles and len(set(handles)) == len(handles),
        )
        require(
            checks,
            f"{name}: exactly the template fields",
            all(set(r) == set(t) for r, t in zip(rows, template, strict=True)),
        )
    require(
        checks,
        "approved equals proposed in everything but at_utc",
        all(
            {**a, "at_utc": None} == {**p, "at_utc": None}
            for a, p in zip(approved, proposals, strict=True)
        ),
    )
    require(checks, "statuses valid", all(r["status"] in STATUSES for r in approved))
    require(checks, "rationales present", all((r["rationale"] or "").strip() for r in approved))
    start, end = utc(authorized_utc), utc(approved_utc)
    require(
        checks,
        "record times after authorization and not after approval",
        all(start <= utc(r["at_utc"]) <= end for r in approved),
    )
    require(checks, "approval time not in the future", end <= datetime.now(UTC))
    counts = Counter(r["status"] for r in approved)
    found = {s: counts[s] for s in STATUSES}
    require(checks, "status counts equal the expected counts", found == expected, str(found))


def intervention_inputs(out: Path, handles: list) -> dict:
    """Official Stage B inputs for the intervention context of each handle.

    The chunk set of an intervention context is the frozen one of its paper with the new
    fragment identities appended; it exists only as lineage of these judgments."""
    import reformulation_study

    from biorag_repro.evaluation import stage_b
    from biorag_repro.retrieval.models import Chunk, ChunkSet, ContextRecord, RankedRetrieval
    from biorag_repro.retrieval.storage import record_ref

    sys.path.insert(0, str(splitting_intervention.REPO / "scripts"))
    import evaluate_final_test as official

    request = json.loads(STAGE_B_REQUEST.read_bytes())
    corpus = splitting_intervention.Corpus()
    _, every = splitting_intervention.items()
    items = {r["item_id"]: every[r["item_id"]] for r in corpus.records}  # the 305 final-test items
    reader = argparse.Namespace(items=items, path=lambda name: Path(request[name]))
    judged = official.stage_a(reader)

    key = out / "stage_b_key_unmasked_DO_NOT_UPLOAD"
    mapping = {r["handle"]: r for r in reformulation_study.read_csv(key / "mapping.csv")}
    wanted = {(mapping[h]["item_id"], mapping[h]["representation"]): h for h in handles}

    def lines(name):
        for row in splitting_intervention.read_jsonl(out / "intervention" / name):
            h = wanted.get((row["item_id"], row["representation"]))
            if h:
                yield h, row

    contexts = {
        h: ContextRecord.model_validate(r["context_record"])
        for h, r in lines("context_records.jsonl")
    }
    ranked = {
        h: RankedRetrieval.model_validate(r["ranked_retrieval"])
        for h, r in lines("retrieval.jsonl")
    }
    result = {}
    for rep in splitting_intervention.REPS:
        here = [h for h in handles if mapping[h]["representation"] == rep]
        if not here:
            continue
        collection = reformulation_study.Collection(
            splitting_intervention.PUBLISHED, corpus.package, rep
        )
        chunks = dict(collection.by_id)
        added: dict[str, list] = {}
        for row in splitting_intervention.read_jsonl(out / f"intervention/new_chunks_{rep}.jsonl"):
            chunk = Chunk.model_validate(row["chunk"])
            chunks[row["chunk_id"]] = chunk
            added.setdefault(chunk.input.paper_id, []).append(row["chunk_id"])
        _, index = corpus.env.index(rep)
        sets = {}
        for ref in index.chunk_sets:
            value = splitting_intervention.read_project_json(
                splitting_intervention.PUBLISHED / ref.logical_ref, ref.sha256, ChunkSet
            )
            paper = value.input.paper_id
            sets[paper] = value.model_copy(
                update={"chunk_ids": [*value.chunk_ids, *added.get(paper, [])]}
            )
        for h in here:
            item = items[mapping[h]["item_id"]]
            document, canonical, stage_a = judged[f"{item.item_id}/{rep}"]
            result[h] = stage_b.Inputs(
                item,
                document,
                stage_a,
                contexts[h],
                ranked[h],
                sets[item.paper_id],
                chunks,
                canonical,
                record_ref(contexts[h]),
                reader.path("analysis_root"),
            )
    return result


def validate_records(approved: list, queue: list, inputs: dict, reviewer: str):
    """(judgments, errors, handles whose official view differs from the queue)."""
    from biorag_repro.evaluation import final_test, stage_b

    entries = {e["handle"]: e for e in queue}
    judgments, errors, mismatched = [], [], []
    with stage_b.reuse_checks():
        for record in approved:
            handle = record["handle"]
            try:
                view, chunk_handles = final_test.stage_b_view(inputs[handle])
                if {"handle": handle, **view} != entries[handle]:
                    mismatched.append(handle)
                    continue
                judged = final_test.judgment_from_record(
                    record, chunk_handles, inputs[handle], reviewer
                )
            except (ValueError, KeyError) as error:
                errors.append(f"{handle}: {type(error).__name__}: {str(error).splitlines()[0]}")
                continue
            judgments.append({"handle": handle, "judgment": judged.model_dump(mode="json")})
    return judgments, errors, mismatched


def require_valid(approved: list, result: tuple, checks: list, label: str = "") -> list:
    judgments, errors, mismatched = result
    require(
        checks,
        label + "official reviewer view of each context equals its frozen queue entry",
        not mismatched,
        " ".join(mismatched),
    )
    require(
        checks,
        label
        + "official rules v2 validator accepts every record (citations, coverage, status rules)",
        not errors and len(judgments) == len(approved),
        "; ".join(errors[:20]),
    )
    return judgments


def validated_judgments(out: Path, approved: list, queue: list, reviewer: str, checks: list):
    inputs = intervention_inputs(out, [r["handle"] for r in approved])
    require(checks, "an intervention context for every handle", len(inputs) == len(approved))
    return require_valid(
        approved, validate_records(approved, queue, inputs, reviewer), checks
    ), inputs


def new_file(path: Path, data: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "xb") as handle:
        handle.write(data)
    return sha256_bytes(data)


def dumps(value) -> bytes:
    return (json.dumps(value, indent=1, ensure_ascii=False) + "\n").encode()


def ingest(args) -> None:
    from biorag_repro.evaluation.stage_a import final_test_scope

    checks: list = []
    target = args.out / "stage_b_ingest" / args.batch
    require(checks, "batch not already ingested", not target.exists())
    files = {"approved": args.approved, "proposed": args.proposals, "review_notes": args.notes}
    data = {k: p.read_bytes() for k, p in files.items()}
    digests = {k: sha256_bytes(v) for k, v in data.items()}
    approved, proposals = json.loads(data["approved"]), json.loads(data["proposed"])
    record, queue, template = authorized_batch(args.out, args.batch, checks)
    expected = {s: 0 for s in STATUSES}
    expected.update({k: int(v) for k, v in (e.split("=") for e in args.expect)})
    check_shape(
        approved,
        proposals,
        queue,
        template,
        expected,
        record["approved_utc"],
        args.approved_utc,
        checks,
    )
    # Final-test items are admitted only here, after the finalized authorization was verified above.
    with final_test_scope():
        judgments, inputs = validated_judgments(
            args.out, approved, queue, record["approved_by"], checks
        )
    require(
        checks,
        "input files unchanged during validation",
        all(sha256_file(files[k]) == digests[k] for k in files),
    )
    counts = dict(Counter(r["status"] for r in approved))
    summary = {
        "batch": args.batch,
        "entries": len(judgments),
        "handles": f"{queue[0]['handle']}-{queue[-1]['handle']}",
        "counts": {s: counts.get(s, 0) for s in STATUSES},
        "checks_passed": f"{len(checks)}/{len(checks)}",
    }
    if args.dry_run:
        print(
            json.dumps(
                {"dry_run": True, **summary, "approved_sha256": digests["approved"]}, indent=1
            )
        )
        return
    for kind, path in files.items():
        copied = new_file(target / "preserved" / path.name, data[kind])
        require(checks, f"{kind} preserved byte for byte", copied == digests[kind])
    sealed = target / "records_DO_NOT_UPLOAD"
    judged_sha = new_file(
        sealed / "judgments.jsonl",
        "".join(
            json.dumps(j, ensure_ascii=False, sort_keys=True) + "\n" for j in judgments
        ).encode(),
    )
    lineage = {
        i.chunk_set.input.paper_id + "/" + i.document.representation: i.chunk_set.chunk_ids
        for i in inputs.values()
    }
    lineage_sha = new_file(sealed / "derived_chunk_set_ids.json", dumps(lineage))
    stamps = sorted({r["at_utc"] for r in approved})
    approval = {
        "schema_version": "intervention_stage_b_batch_approval_v1",
        "scope": "exploratory post hoc intervention: evidence delivery only",
        "batch": args.batch,
        "approved_by": record["approved_by"],
        "approval_statement": args.statement,
        "approved_utc": args.approved_utc,
        "approved_utc_source": "time of the researcher's approval message in the session",
        "record_at_utc_in_approved_file": stamps,
        "approved_file_sha256": digests["approved"],
        "proposed_file_sha256": digests["proposed"],
        "review_notes_sha256": digests["review_notes"],
        "preserved_files": {k: f"preserved/{p.name}" for k, p in files.items()},
        "batch_manifest_sha256": record["review_batch_manifest_sha256"][args.batch],
        "authorization_record_sha256": sha256_file(args.out / RECORD),
        "amendment_sha256": record["amendment_sha256"],
        "judgments_sha256": judged_sha,
        "derived_chunk_set_ids_sha256": lineage_sha,
        "counts": summary["counts"],
        "ai_assistance": "advisory proposals; approved by the researcher without modification",
    }
    approval_sha = new_file(target / "approval_record.json", dumps(approval))
    receipt_sha = new_file(
        target / "validation_receipt.json", dumps({"all_pass": True, **summary, "checks": checks})
    )
    entry = f"""## {args.approved_utc[:10]} — Intervention Stage B {args.batch} judgments approved and ingested

**Decision**
{record["approved_by"]} approved all {len(judgments)} {args.batch} decisions ({summary["handles"]}) without modification. Statement: "{args.statement}" Approval time {args.approved_utc}; the records carry at_utc {", ".join(stamps)}. Approved file SHA-256 `{digests["approved"]}`, proposals `{digests["proposed"]}`, review notes `{digests["review_notes"]}`; batch manifest `{approval["batch_manifest_sha256"]}`. Counts: {summary["counts"]["delivered"]} delivered, {summary["counts"]["not_delivered"]} not_delivered, {summary["counts"]["unresolved"]} unresolved.

**Why**
Intervention Stage B amendment V1, authorized in the entry above.

**Affected**
Private extension data `<splitting>/stage_b_ingest/{args.batch}/`: byte-for-byte copies, validated records, approval record SHA-256 `{approval_sha}`, validation receipt `{receipt_sha}`.

**Impact**
Exploratory evidence delivery only. Proposals were AI-assisted and advisory. All records passed the official rules v2 validator. No earlier judgment changed; no analysis run; no answer generated.{private()["ledger_impact_note"]}

**Status**
Final ({args.batch}).
"""
    new_file(target / "DECISIONS_entry.md", entry.encode())
    before = LEDGER.read_bytes()
    with open(LEDGER, "ab") as handle:
        handle.write(b"\n" + entry.encode())
    require(checks, "ledger appended only", LEDGER.read_bytes() == before + b"\n" + entry.encode())
    names = sorted(p for p in target.rglob("*") if p.is_file())
    sums = new_file(
        target / "SHA256SUMS",
        "".join(f"{sha256_file(p)}  {p.relative_to(target)}\n" for p in names).encode(),
    )
    print(
        json.dumps(
            {
                **summary,
                "approved_sha256": digests["approved"],
                "proposed_sha256": digests["proposed"],
                "notes_sha256": digests["review_notes"],
                "approved_utc": args.approved_utc,
                "record_at_utc": stamps,
                "approval_record_sha256": approval_sha,
                "validation_receipt_sha256": receipt_sha,
                "judgments_sha256": judged_sha,
                "manifest_sha256": sums,
                "ledger_sha256": sha256_file(LEDGER),
            },
            indent=1,
        )
    )


# ---- coordinated ingestion of all approved batches -------------------------------------------

BATCHES = [f"batch_{n:02d}" for n in range(1, 10)]
RUBRIC_REASONS = ("absent_in_context", "unfaithful_in_context", "ambiguous_referent")


def private() -> dict:
    """The recorded, case-specific details of the retained approvals (private expectations)."""
    return L.expectations("splitting_ingest")


def corrections(original: list, corrected: list, handles: list, checks: list, label: str) -> None:
    """The corrected file is the original with only the approved reason-field edit."""
    changed = []
    for old, new in zip(original, corrected, strict=True):
        if {**old, "at_utc": None} == {**new, "at_utc": None}:
            continue
        changed.append(new["handle"])
        fixed = {
            **old,
            "reason": "absent_in_context",
            "missing_components": [
                {k: v for k, v in m.items() if k != "reason"} for m in old["missing_components"]
            ],
        }
        require(
            checks,
            f"{label} {new['handle']}: only the reason fields changed",
            {**fixed, "at_utc": None} == {**new, "at_utc": None},
        )
    require(
        checks,
        f"{label}: corrections are exactly the approved handles",
        changed == handles,
        " ".join(changed),
    )


def check_fields(rows: list, checks: list, label: str) -> None:
    for r in rows:
        h = r["handle"]
        if any(set(m) != {"set_index", "component_index"} for m in r["missing_components"]):
            require(checks, f"{label} {h}: missing_components fields", False)
        if r["status"] == "delivered" and (
            r["reason"] or r["missing_components"] or r["unresolved_reason"]
        ):
            require(checks, f"{label} {h}: delivered record format", False)
        if r["status"] == "not_delivered" and r["reason"] not in RUBRIC_REASONS:
            require(checks, f"{label} {h}: rubric reason vocabulary", False, str(r["reason"]))
        if r["status"] == "unresolved" and not (r["unresolved_reason"] or "").strip():
            require(checks, f"{label} {h}: unresolved record format", False)
    require(checks, f"{label}: record fields and reason vocabulary", True)


def handoff_files(staging: Path, checks: list) -> dict:
    listed = dict(
        reversed(line.split(maxsplit=1))
        for line in (staging / "MANIFEST.sha256").read_text().splitlines()
    )
    present = {str(p.relative_to(staging)) for p in staging.rglob("*") if p.is_file()}
    require(
        checks,
        "handoff manifest covers every payload file",
        {n.removeprefix("./") for n in listed} == present - {"MANIFEST.sha256"},
    )
    require(
        checks,
        "handoff payload matches its manifest",
        all(sha256_file(staging / n) == d for n, d in listed.items()),
    )
    return json.loads((staging / "pass15_stage_b_consolidated_approval_manifest.json").read_bytes())


def preflight(args, checks: list) -> dict:
    """Everything except the official validator. Reads only."""
    out, staging = args.out, args.staging
    ingest_dir = out / "stage_b_ingest"
    require(
        checks,
        "no earlier ingestion record or partial write",
        sorted(p.name for p in ingest_dir.iterdir()) == ["batch_01_received_not_ingested"]
        and not list(out.rglob("judgments.jsonl")),
    )
    require(
        checks,
        "ledger is unchanged since the authorization entry",
        sha256_file(LEDGER) == args.ledger_sha256,
    )
    for line in (out / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        if sha256_file(out / name) != digest:
            require(checks, f"frozen splitting intervention artifact {name}", False)
    require(checks, "frozen splitting intervention artifacts unchanged", True)
    top = handoff_files(staging, checks)
    require(
        checks,
        "handoff document in the archive equals the one given",
        (staging / args.handoff.name).read_bytes() == args.handoff.read_bytes(),
    )
    record = json.loads((out / RECORD).read_bytes())
    require(
        checks,
        "handoff names the authorized amendment",
        top["authorized_amendment_sha256"] == record["amendment_sha256"],
    )
    entries = {f"batch_{b['batch']:02d}": b for b in top["batches"]}
    require(checks, "nine batches selected", sorted(entries) == BATCHES)
    require(
        checks,
        "only the nine selected files are in approved_for_ingestion",
        sorted(p.name for p in (staging / "approved_for_ingestion").iterdir())
        == sorted(e["selected_approved_filename"] for e in entries.values()),
    )
    batches, totals = {}, Counter()
    for name, e in sorted(entries.items()):
        _, queue, template = authorized_batch(out, name, checks)
        paths = {
            "approved": staging / e["selected_approved_archive_path"],
            "proposed": staging
            / "proposals"
            / e.get("selected_proposal", e["original_proposal"])["filename"],
            "original_proposal": staging / "proposals" / e["original_proposal"]["filename"],
            "review_notes": staging / "review_notes" / e["review_notes"]["filename"],
            "provenance": staging / e["approval_provenance_archive_path"],
        }
        digests = {k: sha256_file(p) for k, p in paths.items()}
        require(
            checks,
            f"{name}: artifact fingerprints",
            digests["approved"] == e["selected_approved_artifact"]["sha256"]
            and digests["proposed"] == e.get("selected_proposal", e["original_proposal"])["sha256"]
            and digests["original_proposal"] == e["original_proposal"]["sha256"]
            and digests["review_notes"] == e["review_notes"]["sha256"],
        )
        provenance = json.loads(paths["provenance"].read_bytes())
        if "batches" in provenance:
            part = next(b for b in provenance["batches"] if f"batch_{b['batch']:02d}" == name)
            stated = part["corrected_approved_artifact"]["sha256"]
            event = provenance
        else:
            stated, event = provenance["approved_artifact"]["sha256"], provenance
        require(
            checks, f"{name}: provenance names the approved file", stated == digests["approved"]
        )
        with zipfile.ZipFile(staging / "frozen_review_packages" / e["package"]["filename"]) as z:
            require(
                checks,
                f"{name}: review package holds the frozen local batch files",
                all(
                    z.read(f"{name}/{p.name}") == p.read_bytes()
                    for p in (out / "stage_b_review" / name).iterdir()
                ),
            )
        approved = json.loads(paths["approved"].read_bytes())
        proposed = json.loads(paths["proposed"].read_bytes())
        expected = {s: e["counts"][s] for s in STATUSES}
        check_shape(
            approved,
            proposed,
            queue,
            template,
            expected,
            record["approved_utc"],
            args.approval_utc,
            checks,
        )
        check_fields(approved, checks, name)
        original = json.loads(paths["original_proposal"].read_bytes())
        corrections(original, approved, private()["corrected"].get(name, []), checks, name)
        totals.update(expected)
        batches[name] = {
            "queue": queue,
            "approved": approved,
            "paths": paths,
            "digests": digests,
            "counts": expected,
            "event": event,
            "handles": [r["handle"] for r in approved],
        }
    for old in sorted((staging / "historical").iterdir()):
        name = old.name[:8]
        corrections(
            json.loads(old.read_bytes()),
            batches[name]["approved"],
            private()["corrected"][name],
            checks,
            f"superseded {name}",
        )
    received = (
        out / "stage_b_ingest/batch_01_received_not_ingested/batch_01_approved_decisions.json"
    )
    require(
        checks,
        "rejected Batch 01 file equals the historical copy",
        received.read_bytes() == (staging / "historical" / received.name).read_bytes(),
    )
    handles = [h for n in BATCHES for h in batches[n]["handles"]]
    require(
        checks,
        "445 unique handles I0001-I0445 in order",
        handles == [f"I{n:04d}" for n in range(1, 446)],
    )
    expected = {s: int(v) for s, v in (x.split("=") for x in args.expect)}
    require(
        checks, "cumulative counts", {s: totals[s] for s in STATUSES} == expected, str(dict(totals))
    )
    rows = [r for n in BATCHES for r in batches[n]["approved"]]
    require(
        checks,
        "citation and missing-component totals equal the handoff manifest",
        sum(len(r["citations"]) for r in rows) == top["exact_citations_verified"]
        and sum(len(r["missing_components"]) for r in rows) == top["missing_component_entries"],
    )
    unresolved = private()["unresolved"]
    require(
        checks,
        unresolved["label"],
        [r["handle"] for r in rows if r["status"] == "unresolved"] == unresolved["handles"],
    )
    return {
        "batches": batches,
        "record": record,
        "top": top,
        "rows": rows,
        "queue": [q for n in BATCHES for q in batches[n]["queue"]],
    }


def parity(args, state: dict, inputs: dict, combined: list, checks: list) -> None:
    """The shared-resource path against the existing one-batch path on Batch 01."""
    one = state["batches"]["batch_01"]
    reviewer = state["record"]["approved_by"]
    single, single_inputs = validated_judgments(
        args.out, one["approved"], one["queue"], reviewer, checks
    )
    require(
        checks,
        "parity: Batch 01 judgments identical on both paths",
        dumps(single) == dumps(combined[: len(single)]),
    )
    superseded = json.loads(
        (args.staging / "historical/batch_01_approved_decisions.json").read_bytes()
    )
    first = one["approved"][0]
    broken = [
        {**first, "citations": [{**first["citations"][0], "quote": "text that is not supplied"}]},
        {**first, "citations": first["citations"][:1]},
        {**first, "status": "not_delivered", "reason": None},
    ]
    for label, rows in (
        ("superseded records", superseded),
        ("bad quote", broken[:1]),
        ("incomplete coverage", broken[1:2]),
        ("missing reason", broken[2:]),
    ):
        a = validate_records(rows, one["queue"], single_inputs, reviewer)
        b = validate_records(rows, state["queue"], inputs, reviewer)
        require(
            checks,
            f"parity: {label} rejected identically on both paths",
            a[1] == b[1] and bool(a[1]) and dumps(a[0]) == dumps(b[0]),
        )


def coordinated(args) -> None:
    from biorag_repro.evaluation import stage_b
    from biorag_repro.evaluation.stage_a import final_test_scope
    from biorag_repro.evaluation.stage_b_models import StageBJudgment

    checks: list = []
    state = preflight(args, checks)
    print(f"file preflight passed: {len(checks)} checks", flush=True)
    record, rows = state["record"], state["rows"]
    # Final-test items are admitted only here, after the finalized authorization was verified above.
    with final_test_scope():
        inputs = intervention_inputs(args.out, [r["handle"] for r in rows])
        require(checks, "an intervention context for every handle", len(inputs) == 445)
        combined = require_valid(
            rows,
            validate_records(rows, state["queue"], inputs, record["approved_by"]),
            checks,
            "all batches: ",
        )
        print("official validator accepted all 445", flush=True)
        parity(args, state, inputs, combined, checks)
    require(checks, "ledger still unchanged", sha256_file(LEDGER) == args.ledger_sha256)
    table = {
        n: {
            "handles": f"{b['handles'][0]}-{b['handles'][-1]}",
            **b["counts"],
            "approved_sha256": b["digests"]["approved"],
            "record_at_utc": sorted({r["at_utc"] for r in b["approved"]}),
            "approval_statement": b["event"]["approval_statement"],
            "approval_artifact_recorded_utc": b["event"]["approval_recorded_utc"],
            "exact_batch_approval_message_utc": None,
        }
        for n, b in state["batches"].items()
    }
    if args.preflight_only:
        print(
            json.dumps(
                {"preflight_only": True, "checks_passed": len(checks), "batches": table}, indent=1
            )
        )
        return

    root = args.out / "stage_b_ingest"
    stage, target = root / ".coordinated_v1.staging", root / "coordinated_v1"
    stage.mkdir()
    preserved = stage / "preserved"
    for source, name in (
        (args.archive, args.archive.name),
        (args.handoff, args.handoff.name),
        *(
            (p, f"handoff/{p.relative_to(args.staging)}")
            for p in sorted(args.staging.rglob("*"))
            if p.is_file()
        ),
        *((p, f"earlier_failed_attempt/{p.name}") for p in args.evidence),
    ):
        data = source.read_bytes()
        require_same = new_file(preserved / name, data)
        if require_same != sha256_file(source):
            require(checks, f"preserved {name} byte for byte", False)
    by_handle = {j["handle"]: j for j in combined}
    for n, b in state["batches"].items():
        sealed = stage / "records_DO_NOT_UPLOAD" / n
        table[n]["judgments_sha256"] = new_file(
            sealed / "judgments.jsonl",
            "".join(
                json.dumps(by_handle[h], ensure_ascii=False, sort_keys=True) + "\n"
                for h in b["handles"]
            ).encode(),
        )
    lineage = {
        i.chunk_set.input.paper_id + "/" + i.document.representation: i.chunk_set.chunk_ids
        for i in inputs.values()
    }
    lineage_sha = new_file(
        stage / "records_DO_NOT_UPLOAD/derived_chunk_set_ids.json",
        dumps(dict(sorted(lineage.items()))),
    )
    counts = {s: sum(b["counts"][s] for b in state["batches"].values()) for s in STATUSES}
    approval = {
        "schema_version": "intervention_stage_b_coordinated_approval_v1",
        "scope": "exploratory post hoc intervention: evidence delivery only",
        "approved_by": record["approved_by"],
        "coordinated_approval_statement": args.statement,
        "coordinated_approval_message_utc": args.approval_utc,
        "coordinated_approval_message_utc_source": "session message log",
        "timestamp_limitations": [
            "Exact researcher message times of the individual batch approvals are unavailable.",
            "approval_artifact_recorded_utc and record_at_utc are artifact times, not message times.",
        ],
        "batch_01_first_approval": private()["first_approval"],
        "approved_corrections": private()["corrected"],
        "correction": "per-component reason removed; record reason set to absent_in_context",
        "ai_assistance": "advisory proposals, approved by the researcher",
        "authorization_record_sha256": sha256_file(args.out / RECORD),
        "amendment_sha256": record["amendment_sha256"],
        "handoff_archive_sha256": sha256_file(args.archive),
        "handoff_document_sha256": sha256_file(args.handoff),
        "derived_chunk_set_ids_sha256": lineage_sha,
        "entries": len(combined),
        "counts": counts,
        "batches": table,
    }
    approval_sha = new_file(stage / "approval_record.json", dumps(approval))
    receipt_sha = new_file(
        stage / "validation_receipt.json",
        dumps({"all_pass": True, "checks_passed": len(checks), "checks": checks}),
    )
    listing = "\n".join(
        f"- {n} ({t['handles']}): {t['delivered']}/{t['not_delivered']}/{t['unresolved']}, `{t['approved_sha256']}`"
        for n, t in table.items()
    )
    entry = f"""## {args.approval_utc[:10]} — Intervention Stage B: all 445 approved judgments ingested

**Decision**  
{record["approved_by"]} approved all {len(combined)} newly reviewed intervention Stage B judgments (batches 01-09). Statement: "{args.statement}" Message time {args.approval_utc}. Counts: {counts["delivered"]} delivered, {counts["not_delivered"]} not_delivered, {counts["unresolved"]} unresolved ({", ".join(private()["unresolved"]["handles"])}). Approved files (delivered/not_delivered/unresolved, SHA-256):
{listing}

**Why**  
Intervention Stage B amendment V1 and its authorization. {private()["ledger_why_detail"]}

**Affected**  
Private extension data `<splitting>/stage_b_ingest/coordinated_v1/`: byte-for-byte copies of the handoff and all earlier artifacts, validated records, approval record SHA-256 `{approval_sha}`, validation receipt `{receipt_sha}`.

**Impact**  
Exploratory evidence delivery only; AI-assisted advisory proposals. Exact message times of the individual batch approvals are unavailable; artifact recording times are stored as such. No earlier or reused label changed. No merging, unmasking, analysis or answer generation.{private()["ledger_impact_note"]}

**Status**  
Final (intervention Stage B judgments, batches 01-09).
"""
    new_file(stage / "DECISIONS_entry.md", entry.encode())
    files = sorted(p for p in stage.rglob("*") if p.is_file())
    new_file(
        stage / "SHA256SUMS",
        "".join(f"{sha256_file(p)}  {p.relative_to(stage)}\n" for p in files).encode(),
    )
    require(
        checks,
        "ledger unchanged immediately before publication",
        sha256_file(LEDGER) == args.ledger_sha256 and not target.exists(),
    )
    before = LEDGER.read_bytes()
    stage.rename(target)
    with open(LEDGER, "ab") as handle:
        handle.write(b"\n" + entry.encode())

    # read back what is on disk
    after: list = []
    require(
        after,
        "ledger is the previous bytes plus the entry",
        LEDGER.read_bytes() == before + b"\n" + entry.encode(),
    )
    listed = [line.split(maxsplit=1) for line in (target / "SHA256SUMS").read_text().splitlines()]
    require(
        after,
        "persisted files match their manifest",
        all(sha256_file(target / n) == d for d, n in listed),
    )
    stored = []
    for n in BATCHES:
        stored += splitting_intervention.read_jsonl(
            target / "records_DO_NOT_UPLOAD" / n / "judgments.jsonl"
        )
    require(
        after,
        "445 stored records, handles in order",
        [s["handle"] for s in stored] == [r["handle"] for r in rows],
    )
    with final_test_scope(), stage_b.reuse_checks():
        for s, r in zip(stored, rows, strict=True):
            judged = StageBJudgment.model_validate(s["judgment"])
            stage_b.validate_judgment(judged, inputs[s["handle"]])
            same = (
                all(
                    getattr(judged, k) == r[k]
                    for k in (
                        "status",
                        "reason",
                        "rationale",
                        "at_utc",
                        "unresolved_reason",
                        "flags",
                    )
                )
                and [m.model_dump() for m in judged.missing_components] == r["missing_components"]
                and [(c.set_index, c.component_index, c.text) for c in judged.citations]
                == [(c["set_index"], c["component_index"], c["quote"]) for c in r["citations"]]
                and [c.text for c in judged.conflict_citations]
                == [c["quote"] for c in r["conflict_citations"]]
            )
            if not same:
                require(after, f"stored record {s['handle']} equals the approved record", False)
    require(after, "stored records revalidate and equal the approved records", True)
    require(
        after,
        "stored counts",
        {k: Counter(s["judgment"]["status"] for s in stored)[k] for k in STATUSES} == counts,
    )
    post = new_file(
        target / "persisted_verification.json", dumps({"all_pass": True, "checks": after})
    )
    print(
        json.dumps(
            {
                "ingested": len(stored),
                "counts": counts,
                "preflight_checks": len(checks),
                "persisted_checks": len(after),
                "approval_record_sha256": approval_sha,
                "validation_receipt_sha256": receipt_sha,
                "persisted_verification_sha256": post,
                "manifest_sha256": sha256_file(target / "SHA256SUMS"),
                "ledger_sha256": sha256_file(LEDGER),
                "batches": table,
            },
            indent=1,
        )
    )


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("ingest")
    for name in ("approved", "proposals", "notes"):
        one.add_argument(f"--{name}", type=Path, required=True)
    one.add_argument("--approved-utc", required=True)
    one.add_argument("--batch", required=True)
    one.add_argument("--dry-run", action="store_true")
    many = sub.add_parser("coordinated")
    for name in ("staging", "archive", "handoff"):
        many.add_argument(f"--{name}", type=Path, required=True)
    many.add_argument("--approval-utc", required=True)
    many.add_argument("--ledger-sha256", required=True)
    many.add_argument("--evidence", type=Path, nargs="*", default=[])
    many.add_argument("--preflight-only", action="store_true")
    for each in (one, many):
        each.add_argument("--statement", required=True)
        each.add_argument("--expect", nargs="+", required=True, help="status=count")
        each.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    {"ingest": ingest, "coordinated": coordinated}[args.command](args)


if __name__ == "__main__":
    main()
