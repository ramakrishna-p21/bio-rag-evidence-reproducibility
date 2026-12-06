"""Evidence-delivery review of the alternative retrieval configurations.

    verify   reconfirm the workload, reuse eligibility and context identities of all three
    reuse    full corpus: trace every reused historical judgment to its frozen source records and
             confirm that reused and pending observations cover the planned ones exactly once
    build    masked review batches for one configuration, with packet and decision-format checks;
             later configurations apply the recorded guidance correction
    export   neutral ZIP files of the reviewer guidance and the batches, read back and checked
    ingest   validate one configuration's researcher-approved decisions with the official rules v2
             validator, preserve the files (with any revision history and batch notes), integrate
             the current judgments and freeze them

Retained contexts only: nothing is indexed, retrieved or generated. No judgment is made, changed
or repaired and no delivery estimate is computed here. Outputs are write-once under --out.
"""

import argparse
import contextlib
import io
import json
import re
import zipfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import deferred_arms
import deferred_correctness
import deferred_correctness_prepare
import locations as L
import reformulation_study
import splitting_delivery_ingest
import splitting_intervention
from review_packets import csv_text

from biorag_repro.core.hashing import sha256_bytes, sha256_file
from biorag_repro.core.storage import read_project_json
from biorag_repro.evaluation import final_test, stage_b
from biorag_repro.evaluation.stage_a import final_test_scope, item_digest
from biorag_repro.evaluation.stage_b_models import REVIEW_REASONS, StageBJudgment
from biorag_repro.retrieval.models import ContextRecord

OUT = splitting_intervention.DATA / "alternative_delivery"
DEFERRED_DIR = splitting_intervention.DATA / f"{L.DEFERRED}"
BATCH_DIR = (
    splitting_intervention.DATA
    / f"{L.DEFERRED_BATCH}/batch_extract/run_cb6ff67181325a2fa13575029f8b1912"
)
REQUEST = splitting_intervention.FINAL / "stage_b_inputs_seed731902/request_cfa2ac0_evaluate.json"
LEDGER = L.DECISION_LEDGER
RECORD = "authorization/alternative_delivery_stage_b_authorization_v1.json"
APPROVAL = "authorization/researcher_document_approval_v1.json"
# Prospective reviewer-document correction, used from the second configuration on.
CORRECTION = "design/GUIDANCE_CORRECTION_V1.json"
SESSION_V2 = "design/SESSION_INSTRUCTIONS_V2.md"
# Fixed review order; (eligible historical judgments, new reviews) per configuration.
WORKLOAD = {
    "chunk_robustness": (0, 610),
    "dense_robustness": (0, 610),
    "scope_robustness": (261, 349),
}
# The only configuration with historical reuse and other-publication chunks.
FULL_CORPUS = "scope_robustness"
REUSED = ("reused_exact_context", "reused_identical_content")
NEW = "new_researcher_judgment"
SEED = 20261204
SIZE = 50
LEAKS = re.compile(
    splitting_intervention.LEAKS.pattern
    + r"|_robustness|closed_book|matrix_arm|included_chunk|observation_key"
)
PROBE_UTC = "2000-01-01T00:00:00Z"
INSTRUCTIONS = {
    "chunk_robustness": "authorization/first_configuration_integration_instruction_v1.json",
    "dense_robustness": "authorization/dense_retrieval_integration_instruction_v1.json",
    "scope_robustness": "authorization/full_corpus_integration_instruction_v1.json",
}
SHOWN = {
    "chunk_robustness": "192-token",
    "dense_robustness": "dense BGE retrieval",
    "scope_robustness": "full-corpus BM25",
}
CORRECTNESS = splitting_intervention.DATA / f"{L.DEFERRED}/closure_stage_c/final"
STATUSES = splitting_delivery_ingest.STATUSES
# archive file kind -> folder of the preserved copy
FILE_KINDS = {
    "proposed_original": "proposed",
    "approved": "approved",
    "proposed_revised": "proposed_revised",
    "approved_revised": "approved_revised",
}
REVIEW_METHOD = (
    "AI-assisted advisory proposals from one separate AI chat session for all batches; the "
    "researcher reviewed and approved every batch. Single reviewer; not independent "
    "adjudication; not a fully blinded review."
)
CONSISTENCY_NOTE = (
    "reported by the researcher in the instruction; its report was not supplied and it did "
    "not include the review packets"
)
TIME_NOTE = (
    "record at_utc values are the approved files' batch times; exact message times of the "
    "batch approvals are not available"
)


# ---- pure helpers (tested) -------------------------------------------------------------------


def first_number(arm: str) -> int:
    """Handles are numbered consecutively across configurations in the fixed order."""
    earlier = list(WORKLOAD)[: list(WORKLOAD).index(arm)]
    return 1 + sum(WORKLOAD[a][1] for a in earlier)


def split_batches(entries: list, size: int = SIZE) -> list[list]:
    return [entries[i : i + size] for i in range(0, len(entries), size)]


def corrected(text: str, replacements: list[dict]) -> str:
    """Exact replacements, each of which must match once; anything else is left as it was."""
    for r in replacements:
        if text.count(r["old"]) != 1:
            raise SystemExit(f"correction does not match exactly once: {r['old'][:60]!r}")
        text = text.replace(r["old"], r["new"])
    return text


def listed_reasons(text: str) -> list[set]:
    """Every list of loss reasons written with | separators, as in the task block."""
    names = r"[a-z_]+(?:\s*\|\s*[a-z_]+)+"
    return [set(re.split(r"\s*\|\s*", m)) for m in re.findall(rf"reason:\s+({names})", text)]


def masking_leaks(text: str, supplied: tuple | list = ()) -> list[str]:
    """Identifier matches in a reviewer file. An address domain that belongs to the supplied
    source text (a publication's own contact line) is context and is not a leak."""
    hits = Counter(LEAKS.findall(text))
    hits["@gmail"] -= sum(t.count("@gmail") for t in supplied)
    return sorted(k for k, n in hits.items() if n > 0)


def blank(handle: str) -> dict:
    return {
        "handle": handle,
        "status": None,
        "reason": None,
        "citations": [],
        "missing_components": [],
        "unresolved_reason": None,
        "flags": [],
        "conflict_citations": [],
        "rationale": None,
        "at_utc": None,
    }


def probe(entry: dict, status: str) -> dict:
    """A format-only record that the validator must accept; never stored, never a judgment."""
    record = {
        **blank(entry["handle"]),
        "status": status,
        "rationale": "format probe",
        "at_utc": PROBE_UTC,
    }
    sets = entry["evidence_sets"]
    if status == "unresolved":
        record["unresolved_reason"] = "format probe"
    elif status == "not_delivered":
        record["reason"] = "absent_in_context"
        record["missing_components"] = [
            {"set_index": s, "component_index": 0} for s in range(len(sets))
        ]
    else:
        chunk = next(c for c in entry["chunks"] if c["designated_paper"])
        record["citations"] = [
            {
                "set_index": 0,
                "component_index": n,
                "chunk": chunk["chunk"],
                "quote": chunk["text"][:40],
                "occurrence": 1,
            }
            for n in range(len(sets[0]))
        ]
    return record


def format_problems(record: dict) -> list[str]:
    """The record format of the reviewer guidance (section E), stricter than the schema."""
    status, problems = record["status"], []
    if any(set(m) != {"set_index", "component_index"} for m in record["missing_components"]):
        problems.append("missing_components fields")
    for field, required in (
        ("citations", {"set_index", "component_index", "chunk", "quote"}),
        ("conflict_citations", {"chunk", "quote"}),
    ):
        if any(not required <= set(c) <= required | {"occurrence"} for c in record[field]):
            problems.append(f"{field} fields")
    if bool(record["flags"]) != bool(record["conflict_citations"]):
        problems.append("flag and conflict citations")
    if set(record["flags"]) - {"conflicting_context"}:
        problems.append("unknown flag")
    if not (record["rationale"] or "").strip():
        problems.append("blank rationale")
    unresolved = (record["unresolved_reason"] or "").strip()
    if status == "delivered":
        if record["reason"] or record["missing_components"] or record["unresolved_reason"]:
            problems.append("delivered with a loss or unresolved field")
        if not record["citations"]:
            problems.append("delivered without citations")
    elif status == "not_delivered":
        if record["reason"] not in REVIEW_REASONS:
            problems.append("loss reason")
        if not record["missing_components"] or record["unresolved_reason"] or record["flags"]:
            problems.append("not_delivered fields")
    elif status == "unresolved":
        if record["reason"] or record["missing_components"] or record["flags"] or not unresolved:
            problems.append("unresolved fields")
    else:
        problems.append("status")
    return problems


def quote_problems(record: dict, entry: dict) -> list[str]:
    """Quotes against the frozen queue text, independently of the official validator."""
    chunks = {c["chunk"]: c for c in entry["chunks"]}
    problems = []
    for c in [*record["citations"], *record["conflict_citations"]]:
        chunk = chunks.get(c["chunk"])
        if chunk is None or not chunk["designated_paper"]:
            problems.append(f"{c['chunk']} is not a designated-paper chunk")
            continue
        hits = len(re.findall(f"(?={re.escape(c['quote'])})", chunk["text"])) if c["quote"] else 0
        occurrence = c.get("occurrence")
        if not hits or (occurrence is None and hits > 1) or not 1 <= (occurrence or 1) <= hits:
            problems.append(f"{c['chunk']} quote or occurrence ({hits} found)")
    return problems


def cited_and_missing(record: dict) -> list[tuple]:
    """Components both cited and named missing or unfaithful (a diagnostic, not a failure)."""
    named = {(m["set_index"], m["component_index"]) for m in record["missing_components"]}
    return sorted(named & {(c["set_index"], c["component_index"]) for c in record["citations"]})


def archive_names(batches, instruction: dict) -> dict:
    """(batch, kind) -> member name. Revised batches carry both the historical and revised pair."""
    prefix = instruction.get("archive_prefix", "review_consolidated/")
    names = {}
    for b in batches:
        kinds = ["proposed_original", "approved"]
        if b in instruction.get("revisions", {}):
            kinds += ["proposed_revised", "approved_revised"]
        names |= {(b, k): f"{prefix}review_{b}_{k}.json" for k in kinds}
        if instruction.get("batch_notes"):
            names[b, "notes"] = f"{prefix}review_{b}_notes.md"
        if instruction.get("validation_reports"):  # reviewer-side format reports, not judgments
            revised = b in instruction.get("revisions", {})
            for kind in ["validation", *(["validation_revised"] if revised else [])]:
                names[b, kind] = f"{prefix}review_{b}_{kind}.md"
    return names


def current_kinds(batch: str, instruction: dict) -> tuple[str, str]:
    """(proposal, approval) holding the batch's current decisions."""
    if batch in instruction.get("revisions", {}):
        return "proposed_revised", "approved_revised"
    return "proposed_original", "approved"


def changed_records(before: list, after: list) -> dict:
    """handle -> fields that differ, apart from the approval time."""
    out = {}
    for a, b in zip(before, after, strict=True):
        if a["handle"] != b["handle"]:
            raise SystemExit("revision changes the case order")
        fields = sorted(k for k in set(a) | set(b) if k != "at_utc" and a.get(k) != b.get(k))
        if fields:
            out[a["handle"]] = fields
    return out


def designated_mismatches(entry: dict, included: list, paper: str, papers: dict) -> list[str]:
    """Reviewer-view chunks against the document identity of the included chunk records."""
    if [c["chunk"] for c in entry["chunks"]] != [f"C{n}" for n in range(1, len(included) + 1)]:
        return ["chunk handles"]
    return [
        c["chunk"]
        for c, cid in zip(entry["chunks"], included, strict=True)
        if c["designated_paper"] != (papers[cid] == paper)
    ]


def other_paper_probes(entry: dict) -> list[dict]:
    """Records citing an other-paper chunk, which the validator must reject; never stored."""
    other = next((c for c in entry["chunks"] if not c["designated_paper"]), None)
    if other is None:
        return []
    span = {"chunk": other["chunk"], "quote": other["text"][:40], "occurrence": 1}
    delivery = probe(entry, "delivered")
    delivery["citations"] = [{**c, **span} for c in delivery["citations"]]
    conflict = probe(entry, "delivered")
    conflict.update(flags=["conflicting_context"], conflict_citations=[span])
    return [delivery, conflict]


def chunk_papers(root: Path) -> dict[str, str]:
    """chunk id -> publication of the chunk's own source document, from the chunk records."""
    out = {}
    for path in sorted((root / "corpus/derived/phase5/chunk_set").glob("*.json")):
        if path.name.endswith(".build.json"):
            continue
        cs = json.loads(path.read_bytes())
        lines = (root / cs["chunks"]["logical_ref"]).read_text(encoding="utf-8").splitlines()
        for cid, line in zip(cs["chunk_ids"], lines, strict=True):
            out[cid] = json.loads(line)["input"]["paper_id"]
    return out


def historical_label(sources: list[dict]) -> tuple[str, str]:
    """(status, recorded reasons) of the approved judgments on identical content. Conflicting
    statuses are never chosen between."""
    statuses = {s["status"] for s in sources}
    if len(statuses) != 1:
        raise SystemExit(f"no single historical status: {len(statuses)} among {len(sources)}")
    reasons = sorted({s["reason"] for s in sources if s["reason"]})
    return statuses.pop(), ";".join(reasons)


def covers_once(planned: list, *parts: list) -> bool:
    """The parts are disjoint, hold no duplicate and together are exactly the planned keys."""
    found = [k for part in parts for k in part]
    return len(set(planned)) == len(planned) and sorted(found) == sorted(planned)


def composition(included: list, paper: str, papers: dict) -> tuple[int, int]:
    """(included chunks, of them from the item's publication), from chunk document identity."""
    return len(included), sum(papers[c] == paper for c in included)


def integrate_labels(rows: list[dict], judged: dict, reused: dict) -> None:
    """Every planned observation gets exactly one label: a new approved judgment (by handle) or an
    eligible historical one (by observation key). Both sources must be used up."""
    if not covers_once(
        [r["observation_key"] for r in rows],
        [r["observation_key"] for r in rows if r["handle"]],
        list(reused),
    ):
        raise SystemExit("new and historical judgments do not partition the observations")
    if sorted(r["handle"] for r in rows if r["handle"]) != sorted(judged):
        raise SystemExit("approved judgments do not match the observations one to one")
    for r in rows:
        if r["handle"]:
            record = judged[r["handle"]]
            r["delivery_status"] = record["status"]
            r["delivery_reason"] = record["reason"] or ""
            r["delivery_basis"] = NEW
            continue
        old = reused[r["observation_key"]]
        if not (
            old["historical_basis"] in REUSED
            and r["context_identical_to_confirmatory"]
            and old["historical_status"] == r["confirmatory_delivery_status"]
        ):
            raise SystemExit(f"{r['observation_key']}: historical label is not the carried one")
        r["delivery_status"] = old["historical_status"]
        r["delivery_reason"] = old["historical_reason"]
        r["delivery_basis"] = old["historical_basis"]


def add_retrieval_provenance(rows: list, included: dict, papers: dict, reused: dict) -> list:
    """Full corpus: chunk counts by document identity and the source of every label. Returns the
    observations whose label would need designated-paper text that the context does not hold."""
    undeliverable = []
    for r in rows:
        r["included_chunks"], r["designated_paper_chunks"] = composition(
            included[r["item_id"], r["representation"]], r["paper_id"], papers
        )
        old = reused.get(r["observation_key"])
        r["delivery_source"] = old["source_judgments"] if old else r["handle"]
        if r["delivery_status"] != "not_delivered" and not r["designated_paper_chunks"]:
            undeliverable.append(r["observation_key"])
    return undeliverable


def cited_digests(text: str) -> set:
    return set(re.findall(r"(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])", text))


# ---- shared inputs ---------------------------------------------------------------------------


def authorized(out: Path) -> dict:
    record = json.loads((out / RECORD).read_bytes())
    named = {
        "amendment_sha256": "ALTERNATIVE_DELIVERY_AMENDMENT_V1.md",
        "analysis_plan_sha256": "ANALYSIS_PLAN.md",
        "guidance_notes_sha256": "GUIDANCE_NOTES.md",
        "session_instructions_sha256": "SESSION_INSTRUCTIONS.md",
    }
    for key, name in named.items():
        if sha256_file(out / "design" / name) != record[key]:
            raise SystemExit(f"{name} differs from the authorized file")
    if record["decision"] != "approved":
        raise SystemExit("not authorized")
    approved = json.loads((out / APPROVAL).read_bytes())["approved_documents_sha256"]
    for name, digest in approved.items():
        if sha256_file(out / "design" / name) != digest:
            raise SystemExit(f"{name} differs from the approved file")
    return record


def official_inputs(arms):
    """The official final-test context iterator, scoped to the given configurations."""
    official, ctx = deferred_correctness_prepare.evaluation_inputs(REQUEST, BATCH_DIR)
    _, every = splitting_intervention.items()
    ctx.items = {r["item_id"]: every[r["item_id"]] for r in ctx.package["records"]}
    ctx.in_scope = lambda arm: arm in arms
    return official, ctx


# ---- verify ----------------------------------------------------------------------------------


def verify(args) -> None:
    authorized(args.out)
    checks = deferred_correctness_prepare.Checks()
    folder = args.out / "validation"

    # 1. the retained inventory and a fresh run of the established reuse path
    receipt = json.loads((DEFERRED_DIR / "validation/receipt.json").read_bytes())
    name = "inventory/observations_unmasked.csv"
    checks.add(
        "retained deferred inventory unchanged",
        sha256_file(DEFERRED_DIR / name) == receipt["outputs"][name],
    )
    fresh = folder / "reuse_revalidation"
    with contextlib.redirect_stdout(io.StringIO()):
        deferred_arms.prepare(
            argparse.Namespace(
                batch=BATCH_DIR,
                contexts=splitting_intervention.CONTEXTS,
                items=splitting_intervention.ITEMS,
                published=splitting_intervention.STAGE_A,
                published_context_root=splitting_intervention.PUBLISHED,
                out_dir=fresh,
            )
        )
    checks.add(
        "fresh reuse run reproduces the retained observation table byte for byte",
        sha256_file(fresh / "observations.csv")
        == sha256_file(DEFERRED_DIR / "revalidation/observations.csv"),
    )
    inventory = {r["observation_key"]: r for r in reformulation_study.read_csv(DEFERRED_DIR / name)}
    rows = [
        r for r in reformulation_study.read_csv(fresh / "observations.csv") if r["arm"] in WORKLOAD
    ]
    checks.add("1,830 delivery observations", len(rows) == 1830, str(len(rows)))
    fields = ("stage_b_group", "stage_b_status", "stage_b_basis")
    checks.add(
        "inventory delivery fields equal the fresh run",
        all(r[f] == inventory[r["observation_key"]][f] for r in rows for f in fields),
    )
    pending = [r for r in rows if r["stage_b_status"] == "pending_review"]
    reused = [r for r in rows if r["stage_b_status"] != "pending_review"]
    found = {
        a: (sum(r["arm"] == a for r in reused), sum(r["arm"] == a for r in pending))
        for a in WORKLOAD
    }
    checks.add(
        "261 eligible historical judgments and 1,569 new reviews",
        found == WORKLOAD,
        json.dumps(found),
    )

    # 2. eligibility of every reused judgment, against the confirmatory context itself
    corpus = splitting_intervention.Corpus()
    records = {
        (r["matrix_arm"], r["item_id"], r["condition"]): r for r in corpus.package["records"]
    }
    contents = deferred_arms.chunk_contents(splitting_intervention.PUBLISHED)
    published = {
        (r["item_id"], r["condition"]): r["stage_b_status"]
        for r in reformulation_study.read_csv(splitting_intervention.TABLE)
        if r["matrix_arm"] == "confirmatory" and r["repeat_index"] == "1"
    }
    cache = {}

    def retained(arm, item, rep):
        record = records[arm, item, rep]
        if (arm, item, rep) not in cache:
            ref = record["context_record"]
            value = read_project_json(
                splitting_intervention.PUBLISHED / ref["logical_ref"], ref["sha256"], ContextRecord
            )
            cache[arm, item, rep] = value
        return record, cache[arm, item, rep]

    eligible = 0
    for r in reused:
        key = (r["item_id"], r["representation"])
        a, av = retained(r["arm"], *key)
        b, bv = retained("confirmatory", *key)
        eligible += (
            a["context"] == b["context"]
            and [contents[c] for c in av.included_chunk_ids]
            == [contents[c] for c in bv.included_chunk_ids]
            and published[key] == r["stage_b_status"]
        )
    checks.add(
        "every reused judgment: same item, representation, exact text, ordered chunk "
        "content and published label",
        eligible == len(reused),
        f"{eligible}/{len(reused)}",
    )

    # 3. no other approved source applies to a pending context
    models = splitting_intervention.items()[1]
    _, b_exact, b_content, _, _ = deferred_correctness_prepare.reformulation_judgments(
        splitting_intervention.DATA,
        models,
        splitting_intervention.PUBLISHED,
        contents,
        deferred_correctness_prepare.Checks(),
    )
    package = {
        (r["matrix_arm"], r["item_id"], r["condition"]): r for r in corpus.package["records"]
    }
    keys = deferred_correctness_prepare.content_keys(pending, package, contents)
    checks.add(
        "no reformulation delivery judgment applies to a pending context",
        not any(g in b_exact or k in b_content for g, k in keys.items()),
    )
    split = {
        (r["item_id"], r["representation"], sha256_bytes(r["context"].encode()))
        for r in json.loads(
            (splitting_intervention.DATA / f"{L.SPLITTING}/intervention/contexts.json").read_bytes()
        )["records"]
        if r["context"] != records["confirmatory", r["item_id"], r["representation"]]["context"]
    }
    texts = {
        (
            r["item_id"],
            r["representation"],
            sha256_bytes(records[r["arm"], r["item_id"], r["representation"]]["context"].encode()),
        )
        for r in pending
    }
    checks.add(
        "no newly judged splitting-intervention context has the text of a pending context",
        not split & texts,
        str(len(split & texts)),
    )
    duplicates = len(keys) - len(set(keys.values()))

    # 4. retained identities. Final-test results record the context hash, not the chunk list; the
    # ordered chunks come from the hash-verified context record.
    generated = deferred_arms.load_results(BATCH_DIR)
    identical = 0
    for r in rows:
        key = (r["arm"], r["item_id"], r["representation"])
        record, value = retained(*key)
        result = generated[*key, 1]
        text_sha = sha256_bytes(record["context"].encode())
        identical += (
            value.exact_context == record["context"]
            and result["context_sha256"] in (text_sha, record["context_sha256"])
            and result["included_chunk_ids"] in (None, value.included_chunk_ids)
            and r["included_chunk_ids"].split() == value.included_chunk_ids
        )
    checks.add(
        "1,830 contexts: frozen package text equals the context record and the generator's "
        "recorded context hash",
        identical == 1830,
        f"{identical}/1830",
    )

    # 5. no deterministic rules v2 outcome among pending contexts
    wanted = {(r["arm"], r["item_id"], r["representation"]) for r in pending}
    outcomes = Counter()
    with final_test_scope(), stage_b.reuse_checks():
        official, ctx = official_inputs(tuple(WORKLOAD))
        for coordinate, _, inputs in official.contexts(ctx, official.stage_a(ctx)):
            item, arm, rep = coordinate.split("/")
            if (arm, item, rep) in wanted:
                candidate = stage_b.evaluate(inputs)
                outcomes[stage_b.needs_review_v2(candidate, inputs)] += 1
    checks.add(
        "official rules v2 evaluator routes all 1,569 pending contexts to review",
        outcomes == Counter({True: 1569}),
        str(dict(outcomes)),
    )

    value = {
        "all_pass": all(x["pass"] for x in checks),
        "workload": {a: {"eligible_historical": h, "new_review": n} for a, (h, n) in found.items()},
        "pending_contexts_sharing_an_identical_content_key": duplicates,
        "checks": checks,
    }
    reformulation_study.write_new(
        folder / "workload_and_reuse.json", reformulation_study.dump(value)
    )
    print(json.dumps(value, indent=1))


# ---- reuse -----------------------------------------------------------------------------------


def published_sources(contents: dict) -> dict[str, list[dict]]:
    """content key -> every published confirmatory delivery judgment on that content."""
    found: dict[str, list] = {}
    for path in sorted(
        (splitting_intervention.STAGE_A / "evaluation/stage_b/stage_b_judgment").glob("*.json")
    ):
        if path.name.endswith(".build.json"):
            continue
        j = json.loads(path.read_bytes())
        StageBJudgment.model_validate(j)
        ref = j["context"]
        value = read_project_json(
            splitting_intervention.PUBLISHED / ref["logical_ref"], ref["sha256"], ContextRecord
        )
        text_sha = sha256_bytes(value.exact_context.encode())
        key = deferred_arms.content_key(
            j["item_id"], value.representation, value.included_chunk_ids, contents, text_sha
        )
        found.setdefault(key, []).append(
            {
                "file": path.name,
                "sha256": sha256_file(path),
                "status": j["status"],
                "reason": j["reason"],
                "rules": j["rules"],
                "item_id": j["item_id"],
                "item_sha256": j["item_sha256"],
                "context_ref": ref["logical_ref"],
                "exact": reformulation_study.evidence_key(
                    j["item_id"], value.representation, value.included_chunk_ids, text_sha
                ),
            }
        )
    return found


def trace_reuse(checks) -> tuple[list, list, list, list, dict]:
    """The full-corpus planned observations, split into eligible historical and new, with every
    reused judgment traced to the frozen records. No status is tallied or shown.
    Returns (planned, reused, pending, provenance, package)."""
    receipt = json.loads((DEFERRED_DIR / "validation/receipt.json").read_bytes())
    name = "inventory/observations_unmasked.csv"
    checks.add(
        "retained deferred inventory unchanged",
        sha256_file(DEFERRED_DIR / name) == receipt["outputs"][name],
    )
    rows = [r for r in reformulation_study.read_csv(DEFERRED_DIR / name) if r["arm"] == FULL_CORPUS]
    old = [r for r in rows if r["stage_b_status"] != "pending_review"]
    new = [r for r in rows if r["stage_b_status"] == "pending_review"]
    checks.add(
        "610 planned observations: 305 questions in both representations",
        len(rows) == len({(r["item_id"], r["representation"]) for r in rows}) == 610
        and len({r["item_id"] for r in rows}) == 305,
    )
    checks.add(
        "261 eligible historical judgments and 349 new reviews",
        (len(old), len(new)) == WORKLOAD[FULL_CORPUS]
        and {r["stage_b_basis"] for r in old} <= set(REUSED)
        and {r["stage_b_basis"] for r in new} == {""},
    )

    corpus = splitting_intervention.Corpus()
    models = splitting_intervention.items()[1]
    package = {
        (r["matrix_arm"], r["item_id"], r["condition"]): r for r in corpus.package["records"]
    }
    contents = deferred_arms.chunk_contents(splitting_intervention.PUBLISHED)
    papers = chunk_papers(splitting_intervention.PUBLISHED)
    sources = published_sources(contents)
    table = {
        (r["item_id"], r["condition"]): r
        for r in reformulation_study.read_csv(splitting_intervention.TABLE)
        if r["matrix_arm"] == "confirmatory" and r["repeat_index"] == "1"
    }

    def retained(arm, r):
        record = package[arm, r["item_id"], r["representation"]]
        ref = record["context_record"]
        value = read_project_json(
            splitting_intervention.PUBLISHED / ref["logical_ref"], ref["sha256"], ContextRecord
        )
        text_sha = sha256_bytes(record["context"].encode())
        key = deferred_arms.content_key(
            r["item_id"], r["representation"], value.included_chunk_ids, contents, text_sha
        )
        exact = reformulation_study.evidence_key(
            r["item_id"], r["representation"], value.included_chunk_ids, text_sha
        )
        # the inventory row describes the full-corpus context, not the confirmatory one
        own = arm != r["arm"] or (
            r["included_chunk_ids"].split() == value.included_chunk_ids
            and exact == r["stage_b_group"]
        )
        if not (
            key
            and own
            and value.exact_context == record["context"]
            and value.representation == r["representation"]
        ):
            checks.add(f"context identity {r['observation_key']}", False)
        return record, value, key, exact

    provenance, failed = [], []
    for r in old:
        record, value, key, _ = retained(FULL_CORPUS, r)
        base, base_value, base_key, _ = retained("confirmatory", r)
        found = sources.get(key, [])
        status, reasons = historical_label(found)
        published = table[r["item_id"], r["representation"]]
        total, designated = composition(
            value.included_chunk_ids, models[r["item_id"]].paper_id, papers
        )
        ok = (
            key == base_key
            and record["context"] == base["context"]
            and [contents[c] for c in value.included_chunk_ids]
            == [contents[c] for c in base_value.included_chunk_ids]
            and status == r["stage_b_status"] == published["stage_b_status"]
            and any(s["context_ref"] == base["context_record"]["logical_ref"] for s in found)
            and all(
                s["rules"] == "v2"
                and s["item_id"] == r["item_id"]
                and s["item_sha256"] == item_digest(models[r["item_id"]])
                for s in found
            )
            # R3: only a designated-paper chunk can deliver
            and (status == "not_delivered" or designated > 0)
        )
        if not ok:
            failed.append(r["observation_key"])
        provenance.append(
            {
                "observation_key": r["observation_key"],
                "item_id": r["item_id"],
                "paper_id": r["paper_id"],
                "representation": r["representation"],
                "configuration": FULL_CORPUS,
                "context_sha256": record["context_sha256"],
                "content_key": key,
                "historical_basis": r["stage_b_basis"],
                "historical_status": status,
                "historical_reason": reasons,
                "confirmatory_observation_key": published["observation_key"],
                "included_chunks": total,
                "designated_paper_chunks": designated,
                "source_judgments": json.dumps(
                    [{k: s[k] for k in ("file", "sha256")} for s in found]
                ),
            }
        )
    checks.add(
        "every reused judgment: same item, representation, exact text and ordered chunk "
        "content as the confirmatory context; published rules v2 judgments on the frozen "
        "item with one status, equal to the retained and published label",
        not failed,
        f"{len(old) - len(failed)}/{len(old)} {' '.join(failed[:20])}",
    )
    exact = {s["exact"] for found in sources.values() for s in found}
    open_keys = [retained(FULL_CORPUS, r) for r in new]
    checks.add(
        "no published judgment, consistent or conflicting, applies to a pending context",
        not any(key in sources or group in exact for _, _, key, group in open_keys),
        f"{len(open_keys)} pending",
    )

    return rows, old, new, provenance, package


def reuse(args) -> None:
    """Full-corpus historical reuse, traced to the frozen records."""
    authorized(args.out)
    checks = deferred_correctness_prepare.Checks()
    number = list(WORKLOAD).index(FULL_CORPUS) + 1
    rows, old, new, provenance, package = trace_reuse(checks)
    name = "inventory/observations_unmasked.csv"
    packets, _, mapping = frozen_packets(args.out, number, checks)
    checks.add(
        "review packets (349) and historical reuse (261) cover the 610 planned observations "
        "exactly once",
        covers_once(
            [r["observation_key"] for r in rows],
            [m["observation_key"] for m in mapping.values()],
            [p["observation_key"] for p in provenance],
        ),
    )
    checks.add(
        "packet identities equal the frozen package and the retained inventory",
        packets["entries"] == len(new)
        and all(
            m["context_sha256"]
            == package[FULL_CORPUS, m["item_id"], m["representation"]]["context_sha256"]
            for m in mapping.values()
        ),
    )
    # identity joins of the later integration, on all 610, without any delivery label of the review
    joined = published_labels(
        FULL_CORPUS, [*mapping.values(), *({**p, "handle": ""} for p in provenance)], checks
    )
    checks.add("integration identity join holds 610 observations", len(joined) == 610)

    path = args.out / f"key_unmasked_DO_NOT_UPLOAD/set_{number}_reused_provenance.csv"
    reformulation_study.write_new(
        path, csv_text(sorted(provenance, key=lambda p: p["observation_key"]))
    )
    value = {
        "all_pass": all(x["pass"] for x in checks),
        "configuration": FULL_CORPUS,
        "planned": len(rows),
        "eligible_historical": len(old),
        "new_review": len(new),
        "provenance_sha256": sha256_file(path),
        "contexts_sha256": sha256_file(splitting_intervention.CONTEXTS),
        "published_table_sha256": sha256_file(splitting_intervention.TABLE),
        "inventory_sha256": sha256_file(DEFERRED_DIR / name),
        "mapping_sha256": packets["mapping_sha256"],
        "checks": list(checks),
    }
    reformulation_study.write_new(
        args.out / f"validation/set_{number}_reuse.json", reformulation_study.dump(value)
    )
    print(f"reuse checks passed: {len(checks)}; provenance {value['provenance_sha256']}")


def frozen_reuse(out: Path, number: int, checks) -> tuple[Path, dict, str]:
    """The verified historical-reuse provenance, unchanged since its verification."""
    receipt_path = out / f"validation/set_{number}_reuse.json"
    receipt = json.loads(receipt_path.read_bytes())
    path = out / f"key_unmasked_DO_NOT_UPLOAD/set_{number}_reused_provenance.csv"
    checks.add(
        "historical-reuse provenance unchanged",
        receipt["all_pass"] and sha256_file(path) == receipt["provenance_sha256"],
    )
    return (
        path,
        {r["observation_key"]: r for r in reformulation_study.read_csv(path)},
        sha256_file(receipt_path),
    )


# ---- build -----------------------------------------------------------------------------------


def build(args) -> None:
    authorized(args.out)
    checked = json.loads((args.out / "validation/workload_and_reuse.json").read_bytes())
    if not checked["all_pass"]:
        raise SystemExit("workload verification has not passed")
    checks = deferred_correctness_prepare.Checks()
    number = list(WORKLOAD).index(args.arm) + 1
    pending = {
        (r["item_id"], r["representation"]): r
        for r in reformulation_study.read_csv(DEFERRED_DIR / "inventory/observations_unmasked.csv")
        if r["arm"] == args.arm and r["stage_b_status"] == "pending_review"
    }
    rubric_source = splitting_intervention.DATA / f"{L.SPLITTING}/stage_b_review/batch_01"
    for line in (rubric_source / "MANIFEST.sha256").read_text().splitlines():
        digest, name = line.split()
        checks.add(
            f"established rubric source unchanged: {name}",
            sha256_file(rubric_source / name) == digest,
        )
    base = (rubric_source / "RUBRIC.md").read_text(encoding="utf-8")
    protocol = (splitting_intervention.ORIG / "docs/frozen/EVALUATION_PROTOCOL_V1.md").read_text(
        encoding="utf-8"
    )
    ledger = LEDGER.read_text(encoding="utf-8")
    rules = deferred_correctness_prepare.section(
        ledger, "## 2026-11-11 — Stage B whole-context review rules R1–R7"
    )
    checks.add(
        "rubric still holds the current protocol section 3 and rules R1–R7",
        deferred_correctness_prepare.section(protocol, "## 3. Stage B") in base
        and rules[: rules.index("**Why**")].strip() in base,
    )
    spec = (splitting_intervention.ORIG / "docs/frozen/BENCHMARK_SPEC.md").read_text(
        encoding="utf-8"
    )
    plan = (splitting_intervention.ORIG / "docs/frozen/EXPERIMENT_PLAN.md").read_text(
        encoding="utf-8"
    )

    def line_of(text, start):
        (line,) = [x for x in text.splitlines() if x.startswith(start)]
        return line

    guidance = (
        "\n\n".join(
            [
                "# Evidence-delivery review: complete rubric and approved guidance",
                (
                    "Sections A and B are verbatim extracts of the governing rules. Sections C to E point to "
                    "them, restate development precedents without identifiers, and describe the record format."
                ),
                "## A. Task and rules",
                base.split("\n", 1)[1].strip(),
                "## B. Frozen definitions (verbatim)",
                line_of(spec, "An item also defines"),
                line_of(spec, "**Stage B** examines"),
                line_of(plan, "Stage B uses the **exact final context"),
                (args.out / "design/GUIDANCE_NOTES.md").read_text(encoding="utf-8").strip(),
            ]
        )
        + "\n"
    )
    header = splitting_intervention.packet_header()
    session = (args.out / "design/SESSION_INSTRUCTIONS.md").read_text(encoding="utf-8")
    version = {"guidance_version": 1}
    if number > 1:
        correction = json.loads((args.out / CORRECTION).read_bytes())
        checks.add(
            "assembled guidance before correction is the first configuration's guidance",
            sha256_bytes(guidance.encode())
            == correction["base_guidance_sha256"]
            == sha256_file(args.out / "review/set_1/guidance/GUIDANCE.md"),
        )
        guidance = corrected(guidance, correction["task_block"] + correction["guidance"])
        header = corrected(header, correction["task_block"])
        session = (args.out / SESSION_V2).read_text(encoding="utf-8")
        checks.add(
            "corrected guidance and session instructions are the recorded versions",
            sha256_bytes(guidance.encode()) == correction["corrected_guidance_sha256"]
            and sha256_bytes(session.encode()) == correction["session_instructions_sha256"],
        )
        checks.add(
            "task block lists the validator's loss reasons in guidance and case header",
            listed_reasons(guidance) == listed_reasons(header) == [REVIEW_REASONS],
        )
        if number > 2:
            second = json.loads((args.out / "validation/set_2_packets.json").read_bytes())
            checks.add(
                "guidance and session instructions are those of the second configuration",
                sha256_bytes(guidance.encode()) == second["guidance_sha256"]
                and sha256_bytes(session.encode()) == second["session_instructions_sha256"],
            )
        version = {
            "guidance_version": 2,
            "base_guidance_sha256": correction["base_guidance_sha256"],
            "correction_sha256": sha256_file(args.out / CORRECTION),
            "session_instructions_sha256": sha256_bytes(session.encode()),
        }

    entries, mapping, inputs = {}, {}, {}
    papers, misflagged = chunk_papers(splitting_intervention.PUBLISHED), []
    generated = deferred_arms.load_results(BATCH_DIR)
    traced = 0
    with final_test_scope(), stage_b.reuse_checks():
        official, ctx = official_inputs((args.arm,))
        found = {}
        for coordinate, record, value in official.contexts(ctx, official.stage_a(ctx)):
            item, _, rep = coordinate.split("/")
            if (item, rep) in pending:
                found[json.dumps(final_test.reuse_key(value))] = (item, rep, record, value)
        checks.add(
            "one review question per pending observation",
            len(found) == len(pending) == WORKLOAD[args.arm][1],
            str(len(found)),
        )
        for n, key in enumerate(final_test.review_order(found, SEED), first_number(args.arm)):
            item, rep, record, value = found[key]
            handle = f"E{n:04d}"
            view, chunk_handles = final_test.stage_b_view(value)
            wrapped = "\n\n".join(f"[evidence]\n{c['text']}\n[/evidence]" for c in view["chunks"])
            if wrapped != record["context"]:
                checks.add(f"packet chunks are the exact supplied context {handle}", False)
            result = generated[args.arm, item, rep, 1]
            traced += (
                result["context_sha256"]
                in (sha256_bytes(record["context"].encode()), record["context_sha256"])
                and result["included_chunk_ids"] in (None, list(value.context.included_chunk_ids))
                and pending[item, rep]["included_chunk_ids"].split()
                == list(value.context.included_chunk_ids)
            )
            entries[handle] = {"handle": handle, **view}
            if designated_mismatches(
                entries[handle], list(value.context.included_chunk_ids), value.item.paper_id, papers
            ):
                misflagged.append(handle)
            inputs[handle] = value
            mapping[handle] = {
                "handle": handle,
                "configuration": args.arm,
                "item_id": item,
                "representation": rep,
                "paper_id": value.item.paper_id,
                "observation_key": pending[item, rep]["observation_key"],
                "stage_b_group": pending[item, rep]["stage_b_group"],
                "context_sha256": record["context_sha256"],
                "chunk_handles": json.dumps(chunk_handles),
            }
        checks.add("packet chunks reproduce every supplied context byte for byte", True)
        checks.add(
            "every context matches the generator's recorded context hash and the retained "
            "ordered chunks",
            traced == len(found),
            f"{traced}/{len(found)}",
        )

        checks.add(
            "designated_paper flags equal the document identity of every included chunk",
            not misflagged,
            " ".join(misflagged[:40]),
        )

        # the returned-decision path: official view equality, validator acceptance and rejection
        queue = list(entries.values())
        for status in ("unresolved", "not_delivered", "delivered"):
            records = [probe(e, status) for e in queue]
            splitting_delivery_ingest.require_valid(
                records,
                splitting_delivery_ingest.validate_records(records, queue, inputs, "format probe"),
                checks,
                f"format probe {status}: ",
            )
        one = queue[0]
        bad = probe(one, "not_delivered")
        bad["missing_components"][0]["reason"] = "absent_in_context"
        quote = probe(one, "delivered")
        quote["citations"][0]["quote"] = "text that is not supplied \u0000"
        for label, record in (("per-component reason", bad), ("unsupplied quote", quote)):
            judged, errors, _ = splitting_delivery_ingest.validate_records(
                [record], queue, inputs, "probe"
            )
            checks.add(f"format probe rejected: {label}", not judged and len(errors) == 1)
        for reason in sorted(REVIEW_REASONS):
            value = {**probe(one, "not_delivered"), "reason": reason}
            judged, errors, _ = splitting_delivery_ingest.validate_records(
                [value], queue, inputs, "probe"
            )
            checks.add(f"format probe accepted: not_delivered {reason}", judged and not errors)
        for n, label in enumerate(("citation", "conflict citation")):
            records = [p[n] for e in queue if (p := other_paper_probes(e))]
            judged, errors, _ = splitting_delivery_ingest.validate_records(
                records, queue, inputs, "probe"
            )
            checks.add(
                f"format probe rejected: other-paper {label}, every entry with such a chunk",
                not judged
                and len(errors) == len(records)
                and all("designated-paper" in e for e in errors),
                f"{len(records)} entries",
            )
        shape = [probe(e, "unresolved") for e in queue]
        splitting_delivery_ingest.check_shape(
            shape,
            [{**r, "at_utc": None} for r in shape],
            queue,
            [blank(e["handle"]) for e in queue],
            {"delivered": 0, "not_delivered": 0, "unresolved": len(queue)},
            PROBE_UTC,
            PROBE_UTC,
            checks,
        )

    reviewer = args.out / f"review/set_{number}"
    batches = []
    for b, group in enumerate(split_batches(list(entries.values())), 1):
        folder = reviewer / f"batch_{b:02d}"
        files = {
            "cases.md": header
            + "".join(splitting_intervention.render_entry(e["handle"], e) for e in group),
            "queue.json": reformulation_study.dump(group),
            "decisions_template.json": reformulation_study.dump(
                [blank(e["handle"]) for e in group]
            ),
            "RUBRIC.md": guidance,
        }
        supplied = [c["text"] for e in group for c in e["chunks"]]
        for filename, text in files.items():
            quoted = supplied if filename in ("cases.md", "queue.json") else ()
            if filename != "RUBRIC.md" and (leak := masking_leaks(text, quoted)):
                checks.add(f"masking scan batch {b:02d} {filename}", False, " ".join(leak))
            reformulation_study.write_new(folder / filename, text)
        reformulation_study.write_new(
            folder / "MANIFEST.sha256",
            "".join(f"{sha256_file(folder / f)}  {f}\n" for f in sorted(files)),
        )
        batches.append(
            {
                "batch": f"batch_{b:02d}",
                "first": group[0]["handle"],
                "last": group[-1]["handle"],
                "entries": len(group),
                "cases_md_bytes": len(files["cases.md"].encode()),
                "manifest_sha256": sha256_file(folder / "MANIFEST.sha256"),
            }
        )
    checks.add("masking scan of every reviewer case, queue and template file", True)
    reformulation_study.write_new(reviewer / "guidance/GUIDANCE.md", guidance)
    reformulation_study.write_new(reviewer / "guidance/SESSION_INSTRUCTIONS.md", session)
    reformulation_study.write_new(
        reviewer / "guidance/MANIFEST.sha256",
        "".join(
            f"{sha256_file(reviewer / 'guidance' / f)}  {f}\n"
            for f in ("GUIDANCE.md", "SESSION_INSTRUCTIONS.md")
        ),
    )

    # read back from disk: complete, non-overlapping coverage
    stored = [
        e for b in batches for e in json.loads((reviewer / b["batch"] / "queue.json").read_bytes())
    ]
    expected = [
        f"E{n:04d}" for n in range(first_number(args.arm), first_number(args.arm) + len(pending))
    ]
    checks.add(
        "batches hold every handle exactly once, in order",
        [e["handle"] for e in stored] == expected,
    )
    checks.add(
        "mapping covers every pending observation exactly once",
        sorted(m["observation_key"] for m in mapping.values())
        == sorted(r["observation_key"] for r in pending.values()),
    )
    checks.add("at most 50 per batch", all(b["entries"] <= SIZE for b in batches))

    keys = args.out / "key_unmasked_DO_NOT_UPLOAD"
    earlier = [
        r
        for n in range(1, number)
        for r in reformulation_study.read_csv(keys / f"set_{n}_mapping.csv")
    ]
    checks.add(
        "no handle or observation shared with an earlier configuration",
        not {r["handle"] for r in earlier} & set(mapping)
        and not {r["observation_key"] for r in earlier}
        & {m["observation_key"] for m in mapping.values()},
        f"{len(earlier)} earlier",
    )
    reformulation_study.write_new(
        keys / f"set_{number}_mapping.csv", csv_text(list(mapping.values()))
    )
    receipt = {
        "all_pass": all(x["pass"] for x in checks),
        "configuration": args.arm,
        "entries": len(stored),
        "seed": SEED,
        "guidance_sha256": sha256_bytes(guidance.encode()),
        "established_rubric_sha256": sha256_bytes(base.encode()),
        "mapping_sha256": sha256_file(keys / f"set_{number}_mapping.csv"),
        **version,
        "authorization_record_sha256": sha256_file(args.out / RECORD),
        "document_approval_record_sha256": sha256_file(args.out / APPROVAL),
        "protocol_sha256": sha256_bytes(protocol.encode()),
        "ledger_sha256": sha256_file(LEDGER),
        "benchmark_spec_sha256": sha256_bytes(spec.encode()),
        "experiment_plan_sha256": sha256_bytes(plan.encode()),
        "batches": batches,
        "checks": checks,
    }
    reformulation_study.write_new(
        args.out / f"validation/set_{number}_packets.json", reformulation_study.dump(receipt)
    )
    print(json.dumps({k: v for k, v in receipt.items() if k != "checks"}, indent=1))
    print(f"checks passed: {len(checks)}")


# ---- export ----------------------------------------------------------------------------------


def read_back(target: Path, receipt: dict, mapping: dict, checks) -> None:
    """The exported ZIP files as a reviewer receives them."""
    handles, number = [], 0
    for path in sorted(target.glob("*.zip")):
        with zipfile.ZipFile(path) as archive:
            name = path.stem
            data = {n.removeprefix(f"{name}/"): archive.read(n) for n in archive.namelist()}
        expected = (
            {"GUIDANCE.md", "SESSION_INSTRUCTIONS.md"}
            if name == "reviewer_guidance"
            else {"RUBRIC.md", "cases.md", "queue.json", "decisions_template.json"}
        )
        checks.add(
            f"{path.name}: only the reviewer files", set(data) == expected | {"MANIFEST.sha256"}
        )
        listed = [x.split() for x in data["MANIFEST.sha256"].decode().splitlines()]
        checks.add(
            f"{path.name}: manifest",
            {f for _, f in listed} == expected
            and all(sha256_bytes(data[f]) == d for d, f in listed),
        )
        rubric = data.get("RUBRIC.md", data.get("GUIDANCE.md"))
        checks.add(
            f"{path.name}: recorded guidance", sha256_bytes(rubric) == receipt["guidance_sha256"]
        )
        queue = json.loads(data["queue.json"]) if "queue.json" in data else []
        supplied = [c["text"] for e in queue for c in e.get("chunks", ())]
        leaks = [
            m
            for f in data
            if f not in ("RUBRIC.md", "GUIDANCE.md", "MANIFEST.sha256")
            for m in masking_leaks(
                data[f].decode(), supplied if f in ("cases.md", "queue.json") else ()
            )
        ]
        checks.add(
            f"{path.name}: no identifier, representation or configuration name",
            not leaks and not masking_leaks(path.name),
            " ".join(leaks),
        )
        if name == "reviewer_guidance":
            continue
        number += 1
        group = [e["handle"] for e in queue]
        checks.add(
            f"{path.name}: blank template in queue order",
            json.loads(data["decisions_template.json"]) == [blank(h) for h in group],
        )
        checks.add(
            f"{path.name}: one case per queue entry, in order",
            re.findall(r"^## (E\d{4})\b", data["cases.md"].decode(), re.MULTILINE) == group,
        )
        handles += group
    checks.add("every batch exported", number == len(receipt["batches"]))
    checks.add(
        "each handle exactly once and one to one with the mapping",
        len(handles) == len(set(handles)) == receipt["entries"]
        and sorted(handles) == sorted(mapping),
    )


def export(args) -> None:
    number = list(WORKLOAD).index(args.arm) + 1
    checks = deferred_correctness_prepare.Checks()
    receipt, _, mapping = frozen_packets(args.out, number, checks)
    reviewer = args.out / f"review/set_{number}"
    args.to.mkdir()
    packages = {"reviewer_guidance": reviewer / "guidance"} | {
        f"review_{b['batch']}": reviewer / b["batch"] for b in receipt["batches"]
    }
    digests = {}
    for name, folder in packages.items():
        listed = dict(
            line.split()[::-1] for line in (folder / "MANIFEST.sha256").read_text().splitlines()
        )
        if any(sha256_file(folder / f) != d for f, d in listed.items()):
            raise SystemExit(f"changed file in {folder.name}")
        files = [*sorted(listed), "MANIFEST.sha256"]
        target = args.to / f"{name}.zip"
        with zipfile.ZipFile(target, "x", zipfile.ZIP_DEFLATED) as archive:
            for f in files:
                archive.writestr(f"{name}/{f}", (folder / f).read_bytes())
        with zipfile.ZipFile(target) as archive:
            if archive.testzip() or any(
                archive.read(f"{name}/{f}") != (folder / f).read_bytes() for f in files
            ):
                raise SystemExit(f"{target.name} differs from its source")
        digests[target.name] = sha256_file(target)
        print(f"{digests[target.name]}  {target.name}")
    read_back(args.to, receipt, mapping, checks)
    reformulation_study.write_new(
        args.out / f"validation/set_{number}_export.json",
        reformulation_study.dump({"all_pass": True, "zip_sha256": digests, "checks": list(checks)}),
    )
    print(f"export checks passed: {len(checks)}")


# ---- ingest ----------------------------------------------------------------------------------


def frozen_packets(out: Path, number: int, checks) -> tuple[dict, dict, dict]:
    """The exported queues, templates and unmasked mapping, unchanged since the packet build."""
    receipt = json.loads((out / f"validation/set_{number}_packets.json").read_bytes())
    mapping_path = out / f"key_unmasked_DO_NOT_UPLOAD/set_{number}_mapping.csv"
    checks.add("packet build receipt passed", receipt["all_pass"])
    checks.add("unmasked mapping unchanged", sha256_file(mapping_path) == receipt["mapping_sha256"])
    batches = {}
    for b in receipt["batches"]:
        folder = out / f"review/set_{number}" / b["batch"]
        listed = [x.split() for x in (folder / "MANIFEST.sha256").read_text().splitlines()]
        checks.add(
            f"{b['batch']} packet unchanged",
            sha256_file(folder / "MANIFEST.sha256") == b["manifest_sha256"]
            and all(sha256_file(folder / f) == d for d, f in listed),
        )
        batches[b["batch"]] = {
            "queue": json.loads((folder / "queue.json").read_bytes()),
            "template": json.loads((folder / "decisions_template.json").read_bytes()),
            "manifest_sha256": b["manifest_sha256"],
        }
    return receipt, batches, {r["handle"]: r for r in reformulation_study.read_csv(mapping_path)}


def published_labels(arm: str, observations: list[dict], checks) -> list[dict]:
    """One row per observation with the confirmatory delivery label and both correctness labels.
    Observations without a handle carry a historical delivery judgment."""
    for line in (CORRECTNESS / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        if name.endswith(("correctness.csv", "as_published.csv")):
            checks.add(
                f"finalized correctness unchanged: {name}",
                sha256_file(CORRECTNESS / name) == digest,
            )

    def first(name, wanted):
        return {
            (r["item_id"], r["representation"]): r
            for r in reformulation_study.read_csv(CORRECTNESS / name)
            if r["arm"] == wanted and r["repeat"] == "1"
        }

    own = first("deferred_correctness.csv", arm)
    base = first("confirmatory_correctness_as_published.csv", "confirmatory")
    delivery = {
        (r["item_id"], r["condition"]): r
        for r in reformulation_study.read_csv(splitting_intervention.TABLE)
        if r["matrix_arm"] == "confirmatory" and r["repeat_index"] == "1"
    }
    rows = []
    for m in observations:
        key = (m["item_id"], m["representation"])
        a, b, d = own[key], base[key], delivery[key]
        if not (
            a["observation_key"] == m["observation_key"]
            and b["observation_key"] == d["observation_key"]
            and a["paper_id"] == b["paper_id"] == d["paper_id"] == m["paper_id"]
        ):
            checks.add(f"label identities {m['observation_key']}", False)
        rows.append(
            {
                "item_id": key[0],
                "paper_id": m["paper_id"],
                "answer_class": a["answer_class"],
                "representation": key[1],
                "configuration": arm,
                "handle": m["handle"],
                "observation_key": m["observation_key"],
                "context_sha256": m["context_sha256"],
                "correctness": a["correctness"],
                "confirmatory_observation_key": b["observation_key"],
                "confirmatory_delivery_status": d["stage_b_status"],
                "confirmatory_correctness": b["correctness"],
            }
        )
    checks.add(
        "labels joined on matching observation and publication identities",
        len(rows) == len(own) == len(base) == len(delivery) == len(observations),
    )
    return sorted(rows, key=lambda r: (r["item_id"], r["representation"]))


def ingest(args) -> None:
    record = authorized(args.out)
    instruction_path = args.out / INSTRUCTIONS[args.arm]
    instruction = json.loads(instruction_path.read_bytes())
    approval = json.loads((args.out / APPROVAL).read_bytes())
    checks = deferred_correctness_prepare.Checks()
    number = list(WORKLOAD).index(args.arm) + 1
    target = args.out / f"ingest/set_{number}"
    staging = args.out / f"ingest/.set_{number}.staging"
    checks.add("instruction names this configuration", instruction["configuration"] == args.arm)
    checks.add(
        "no earlier ingestion or partial write", not target.exists() and not staging.exists()
    )
    ledger_before = LEDGER.read_bytes()

    # 1. the frozen packets and the received archive
    receipt, packets, mapping = frozen_packets(args.out, number, checks)
    archive_sha = sha256_file(args.archive)
    checks.add(
        "archive is the one named in the instruction",
        archive_sha == instruction["archive_sha256"],
        archive_sha,
    )
    guidance = instruction.get("guidance_approval")
    if guidance:
        folder = args.out / f"review/set_{number}/guidance"
        checks.add(
            "approved guidance and session instructions are the ones exported",
            guidance["guidance_sha256"]
            == receipt["guidance_sha256"]
            == sha256_file(folder / "GUIDANCE.md")
            and guidance["session_instructions_sha256"]
            == receipt["session_instructions_sha256"]
            == sha256_file(folder / "SESSION_INSTRUCTIONS.md"),
        )
    deferred_correctness.extract(args.archive, args.work / "archive", checks)
    revisions = instruction.get("revisions", {})
    checks.add("revised batches are batches of this configuration", set(revisions) <= set(packets))
    names = archive_names(packets, instruction)
    present = {
        str(p.relative_to(args.work / "archive"))
        for p in (args.work / "archive").rglob("*")
        if p.is_file()
    }
    checks.add(
        "archive holds exactly the expected proposal, approval and note files",
        present == set(names.values()),
        f"{len(present)} files",
    )
    data = {k: (args.work / "archive" / n).read_bytes() for k, n in names.items()}

    # 2. structure, record format, quotations and revision history, per batch
    window = (approval["approval_message_utc"][:19] + "Z", instruction["approval_message_utc"])
    table, rows, queue, problems, overlap, history = {}, [], [], [], [], []
    quotes_in_revised = 0
    for name, packet in packets.items():
        kinds = [k for b, k in names if b == name and k in FILE_KINDS]
        files = {k: json.loads(data[name, k]) for k in kinds}
        for proposal, approved_kind in zip(kinds[::2], kinds[1::2], strict=True):
            proposed, approved = files[proposal], files[approved_kind]
            counts = Counter(r["status"] for r in proposed)
            found: list = []
            splitting_delivery_ingest.check_shape(
                approved,
                proposed,
                packet["queue"],
                packet["template"],
                {s: counts[s] for s in STATUSES},
                *window,
                found,
            )
            checks.add(
                f"{name} {approved_kind}: shape, order, fields, timestamps; equals "
                f"{proposal} but at_utc",
                all(c["pass"] for c in found),
                f"{len(found)} checks",
            )
            checks.add(
                f"{name} {approved_kind}: one approval-file time",
                len({r["at_utc"] for r in approved}) == 1,
            )
            for r, entry in zip(approved, packet["queue"], strict=True):
                problems += [
                    f"{approved_kind} {r['handle']}: {p}"
                    for p in format_problems(r) + quote_problems(r, entry)
                ]
        proposal, approved_kind = current_kinds(name, instruction)
        approved = files[approved_kind]
        if name in revisions:
            changed = changed_records(files["proposed_original"], files["proposed_revised"])
            status = {k: {r["handle"]: r["status"] for r in v} for k, v in files.items()}
            checks.add(
                f"{name}: only the declared records changed, with the declared statuses",
                changed == changed_records(files["approved"], files["approved_revised"])
                and {
                    h: [status["proposed_original"][h], status["proposed_revised"][h]]
                    for h in changed
                }
                == revisions[name],
                json.dumps(changed),
            )
            checks.add(
                f"{name}: revised approval is later than the historical one",
                files["approved"][0]["at_utc"] < approved[0]["at_utc"],
            )
            history += [
                {
                    "batch": name,
                    "handle": h,
                    "fields_changed": f,
                    "status_before": revisions[name][h][0],
                    "status_after": revisions[name][h][1],
                }
                for h, f in changed.items()
            ]
            quotes_in_revised += sum(
                len(r["citations"]) + len(r["conflict_citations"]) for r in approved
            )
        if instruction.get("batch_notes"):
            text = data[name, "notes"].decode()
            digests = {k: sha256_bytes(data[name, k]) for k in kinds}
            reports = {
                sha256_bytes(v)
                for (b, k), v in data.items()
                if b == name and k.startswith("validation")
            }
            cited = cited_digests(text)
            wanted = set(kinds) if name in revisions else {"proposed_original"}
            checks.add(
                f"{name} notes: every cited hash is a batch file, and the proposals "
                "(all files of a revised batch) are cited",
                cited <= set(digests.values()) | reports and {digests[k] for k in wanted} <= cited,
            )
        for kind in (k for b, k in names if b == name and k.startswith("validation")):
            checks.add(
                f"{name} {kind}: cited hashes are files of the batch",
                cited_digests(data[name, kind].decode())
                <= {sha256_bytes(v) for (b, k), v in data.items() if b == name},
            )
            checks.add(
                f"{name} notes: state every approval-file time",
                all(files[k][0]["at_utc"] in text for k in kinds[1::2]),
            )
        counts = Counter(r["status"] for r in approved)
        table[name] = {
            "handles": f"{packet['queue'][0]['handle']}-{packet['queue'][-1]['handle']}",
            "entries": len(approved),
            **{s: counts[s] for s in STATUSES},
            "current_files": [proposal, approved_kind],
            "files_sha256": {k: sha256_bytes(v) for (b, k), v in data.items() if b == name},
            "record_at_utc": {k: files[k][0]["at_utc"] for k in kinds[1::2]},
            "packet_manifest_sha256": packet["manifest_sha256"],
        }
        overlap += [r["handle"] for r in approved if cited_and_missing(r)]
        rows += approved
        queue += packet["queue"]
    checks.add(
        "record format and quotations of every record", not problems, "; ".join(problems[:40])
    )
    declared = {h: v[1] for batch in revisions.values() for h, v in batch.items()}
    declared |= instruction.get("retained", {})
    current = {r["handle"]: r["status"] for r in rows}
    checks.add(
        "current statuses of the reassessed cases are the approved resolutions",
        all(current[h] == s for h, s in declared.items()),
        json.dumps(declared),
    )
    if "revised_quotations" in instruction:
        checks.add(
            "quotations in the revised batches as reported",
            quotes_in_revised == instruction["revised_quotations"],
            str(quotes_in_revised),
        )
    first, total = first_number(args.arm), WORKLOAD[args.arm][1]
    handles = [f"E{n:04d}" for n in range(first, first + total)]
    checks.add(
        "every handle exactly once, in order",
        [r["handle"] for r in rows] == handles
        and [e["handle"] for e in queue] == handles
        and sorted(mapping) == handles,
    )

    # 3. record identities and labels
    inventory = {
        r["observation_key"]: r
        for r in reformulation_study.read_csv(DEFERRED_DIR / "inventory/observations_unmasked.csv")
        if r["arm"] == args.arm and r["stage_b_status"] == "pending_review"
    }
    checks.add(
        "handles map one to one onto the pending observations",
        sorted(m["observation_key"] for m in mapping.values()) == sorted(inventory)
        and all(
            (m["configuration"], m["item_id"], m["representation"], m["stage_b_group"])
            == (
                args.arm,
                *(
                    inventory[m["observation_key"]][k]
                    for k in ("item_id", "representation", "stage_b_group")
                ),
            )
            for m in mapping.values()
        ),
    )
    reused, reuse_path, reuse_receipt = {}, None, None
    if WORKLOAD[args.arm][0]:
        reuse_path, reused, reuse_receipt = frozen_reuse(args.out, number, checks)
        provenance = trace_reuse(checks)[3]
        checks.add(
            "a fresh trace of every reused judgment reproduces the frozen provenance",
            csv_text(sorted(provenance, key=lambda p: p["observation_key"])).encode()
            == reuse_path.read_bytes(),
        )
    checks.add(
        "eligible historical judgments", len(reused) == WORKLOAD[args.arm][0], str(len(reused))
    )
    integrated = published_labels(
        args.arm, [*mapping.values(), *({**r, "handle": ""} for r in reused.values())], checks
    )
    corpus = splitting_intervention.Corpus()
    contexts = {
        (r["matrix_arm"], r["item_id"], r["condition"]): r["context"]
        for r in corpus.package["records"]
    }
    for r in integrated:
        key = (r["item_id"], r["representation"])
        r["context_identical_to_confirmatory"] = (
            contexts[args.arm, *key] == contexts["confirmatory", *key]
        )

    # 4. the official validator against the retained contexts and evidence sets
    wanted = {(m["item_id"], m["representation"]): h for h, m in mapping.items()}
    entries = {e["handle"]: e for e in queue}
    inputs, differing = {}, []
    with final_test_scope(), stage_b.reuse_checks():
        official, ctx = official_inputs((args.arm,))
        for coordinate, source, value in official.contexts(ctx, official.stage_a(ctx)):
            item, _, rep = coordinate.split("/")
            handle = wanted.get((item, rep))
            if handle is None:
                continue
            inputs[handle], m = value, mapping[handle]
            view, chunk_handles = final_test.stage_b_view(value)
            wrapped = "\n\n".join(
                f"[evidence]\n{c['text']}\n[/evidence]" for c in entries[handle]["chunks"]
            )
            if not (
                {"handle": handle, **view} == entries[handle]
                and wrapped == source["context"]
                and source["context_sha256"] == m["context_sha256"]
                and chunk_handles == json.loads(m["chunk_handles"])
                and (value.item.item_id, value.item.paper_id) == (item, m["paper_id"])
            ):
                differing.append(handle)
        checks.add("a retained context for every handle", len(inputs) == total, str(len(inputs)))
        checks.add(
            "queue entry, exact context, hash, chunk identities and evidence sets agree",
            not differing,
            " ".join(differing[:40]),
        )
        print(f"file and identity checks passed ({len(checks)}); official validation", flush=True)
        result = splitting_delivery_ingest.validate_records(
            rows, queue, inputs, instruction["approved_by"]
        )
        if result[1] or result[2]:
            print(json.dumps({"errors": result[1], "view_mismatches": result[2]}, indent=1))
        judged = splitting_delivery_ingest.require_valid(rows, result, checks, "all records: ")

    checks.add(
        "input files unchanged during validation",
        sha256_file(args.archive) == archive_sha
        and all(
            sha256_file(args.work / "archive" / n) == sha256_bytes(data[k])
            for k, n in names.items()
        ),
    )
    integrate_labels(integrated, {r["handle"]: r for r in rows}, reused)
    checks.add(
        "every planned observation labelled exactly once",
        len(integrated) == sum(WORKLOAD[args.arm]),
    )
    if args.arm == FULL_CORPUS:
        included = {}
        for planned in corpus.package["records"]:
            if planned["matrix_arm"] == args.arm:
                ref = planned["context_record"]
                context = read_project_json(
                    splitting_intervention.PUBLISHED / ref["logical_ref"],
                    ref["sha256"],
                    ContextRecord,
                )
                included[planned["item_id"], planned["condition"]] = context.included_chunk_ids
        undeliverable = add_retrieval_provenance(
            integrated, included, chunk_papers(splitting_intervention.PUBLISHED), reused
        )
        checks.add(
            "no delivered or unresolved label without a designated-paper chunk (R3)",
            not undeliverable,
            " ".join(undeliverable[:20]),
        )

    # 5. preserve, record, integrate; publish only after reading back
    write = splitting_delivery_ingest.new_file
    copies = {"preserved/review_consolidated.zip": args.archive.read_bytes()} | {
        f"preserved/{FILE_KINDS.get(k, k)}/{Path(names[b, k]).name}": v
        for (b, k), v in data.items()
    }
    for name, content in copies.items():
        write(staging / name, content)
    checks.add(
        "preserved files equal the received bytes",
        all((staging / n).read_bytes() == c for n, c in copies.items()),
    )
    if reuse_path:
        write(staging / "records_DO_NOT_UPLOAD/reused_provenance.csv", reuse_path.read_bytes())
    judged_path = staging / "records_DO_NOT_UPLOAD/judgments.jsonl"
    write(
        judged_path,
        "".join(json.dumps(j, ensure_ascii=False, sort_keys=True) + "\n" for j in judged).encode(),
    )
    stored = splitting_intervention.read_jsonl(judged_path)
    with final_test_scope(), stage_b.reuse_checks():
        for s, r in zip(stored, rows, strict=True):
            value = StageBJudgment.model_validate(s["judgment"])
            stage_b.validate_judgment(value, inputs[s["handle"]])
            if not (
                s["handle"] == r["handle"]
                and all(
                    getattr(value, k) == r[k]
                    for k in (
                        "status",
                        "reason",
                        "rationale",
                        "at_utc",
                        "unresolved_reason",
                        "flags",
                    )
                )
                and [m.model_dump() for m in value.missing_components] == r["missing_components"]
                and [(c.set_index, c.component_index, c.text) for c in value.citations]
                == [(c["set_index"], c["component_index"], c["quote"]) for c in r["citations"]]
                and [c.text for c in value.conflict_citations]
                == [c["quote"] for c in r["conflict_citations"]]
            ):
                checks.add(f"stored record {s['handle']} equals the approved record", False)
    checks.add("stored judgments revalidate and equal the approved records", len(stored) == total)
    integrated_sha = write(
        staging / "integrated/delivery_observations.csv", csv_text(integrated).encode()
    )
    counts = Counter(r["status"] for r in rows)
    counts = {s: counts[s] for s in STATUSES}
    frozen = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    summary = {
        "schema_version": "alternative_delivery_approval_v1",
        "scope": "exploratory, retrospective evidence delivery",
        "configuration": args.arm,
        "entries": len(rows),
        "counts": counts,
        "reason_counts": dict(Counter(r["reason"] for r in rows if r["reason"])),
        "approved_by": instruction["approved_by"],
        "instruction": instruction,
        "review_method": instruction.get("review_method", REVIEW_METHOD),
        "consolidated_consistency_review": instruction.get("consistency_review", CONSISTENCY_NOTE),
        "timestamp_limitations": instruction.get("timestamp_limitations", [TIME_NOTE]),
        "revisions": history,
        "guidance_approval": guidance,
        "guidance_version": receipt.get("guidance_version", 1),
        "diagnostic_cited_and_missing_components": overlap,
        "batches": table,
        "archive_sha256": archive_sha,
        "authorization_record_sha256": sha256_file(args.out / RECORD),
        "document_approval_record_sha256": sha256_file(args.out / APPROVAL),
        "instruction_record_sha256": sha256_file(instruction_path),
        "amendment_sha256": record["amendment_sha256"],
        "analysis_plan_sha256": record["analysis_plan_sha256"],
        "guidance_sha256": receipt["guidance_sha256"],
        "judgments_sha256": sha256_file(judged_path),
        "integrated_sha256": integrated_sha,
        "frozen_utc": frozen,
    }
    carried = ""
    if reused:
        totals = Counter(r["delivery_status"] for r in integrated)
        summary |= {
            "reused_historical": len(reused),
            "reuse_receipt_sha256": reuse_receipt,
            "reused_provenance_sha256": sha256_file(reuse_path),
            "integrated_counts": {s: totals[s] for s in STATUSES},
        }
        carried = (
            f" {len(reused)} eligible historical judgments were carried unchanged, "
            f"unresolved ones included; integrated table of {len(integrated)} observations."
        )
    approval_sha = write(
        staging / "approval_record.json", reformulation_study.dump(summary).encode()
    )
    receipt_sha = write(
        staging / "validation_receipt.json",
        reformulation_study.dump({"all_pass": True, "checks": list(checks)}).encode(),
    )
    shown = SHOWN[args.arm]
    revised = (
        "; ".join(f"{h['handle']} {h['status_before']} to {h['status_after']}" for h in history)
        or "none"
    )
    entry = f"""## {frozen[:10]} — Alternative-configuration delivery, {shown}: {len(rows)} approved judgments integrated and frozen (recorded {frozen})

**Decision**
Researcher instruction in the session (message time {instruction["approval_message_utc"]}): "{instruction["statements_verbatim"]["authorization"]}" Method as stated: "{instruction["statements_verbatim"]["methodology"]}" The {shown} configuration's judgments were validated and frozen: {counts["delivered"]} delivered, {counts["not_delivered"]} not_delivered, {counts["unresolved"]} unresolved. Approved revisions applied as current decisions: {revised}.

**Why**
Exploratory Stage B amendment V1 and the approved analysis-timing interpretation: judgments are completed, approved and frozen before results are calculated.

**Affected**
Private `alternative_delivery/ingest/set_{number}/`: received archive `{archive_sha}`, all received files preserved, validated records, integrated table `{integrated_sha}`, approval record `{approval_sha}`, validation receipt `{receipt_sha}`. Guidance version {receipt.get("guidance_version", 1)}.

**Impact**
All {len(rows)} current records passed the official rules v2 validator against their retained contexts; none was repaired or changed during integration.{carried} {instruction.get("review_method", REVIEW_METHOD)} No earlier label changed.

**Status**
Final ({shown} delivery judgments).
"""
    write(staging / "DECISIONS_entry.md", entry.encode())
    files = sorted(p for p in staging.rglob("*") if p.is_file())
    write(
        staging / "SHA256SUMS",
        "".join(f"{sha256_file(p)}  {p.relative_to(staging)}\n" for p in files).encode(),
    )
    checks.add("ledger unchanged during validation", LEDGER.read_bytes() == ledger_before)
    staging.rename(target)
    with open(LEDGER, "ab") as handle:
        handle.write(b"\n" + entry.encode())
    checks.add(
        "ledger is the previous bytes plus the entry",
        LEDGER.read_bytes() == ledger_before + b"\n" + entry.encode(),
    )
    print(
        json.dumps(
            {
                "ingested": len(rows),
                "counts": counts,
                "checks_passed": len(checks),
                "cited_and_missing_records": len(overlap),
                "frozen_utc": frozen,
                "approval_record_sha256": approval_sha,
                "validation_receipt_sha256": receipt_sha,
                "integrated_sha256": integrated_sha,
                "manifest_sha256": sha256_file(target / "SHA256SUMS"),
            },
            indent=1,
        )
    )


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("verify", "reuse", "build", "export", "ingest"))
    parser.add_argument("--arm", choices=tuple(WORKLOAD), default="chunk_robustness")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--to", type=Path, help="export: new folder for the ZIP files")
    parser.add_argument("--archive", type=Path, help="ingest: consolidated decisions ZIP")
    parser.add_argument("--work", type=Path, help="ingest: new folder for the extracted archive")
    args = parser.parse_args(argv)
    commands = {
        "verify": verify,
        "reuse": reuse,
        "build": build,
        "export": export,
        "ingest": ingest,
    }
    commands[args.command](args)


if __name__ == "__main__":
    main()
