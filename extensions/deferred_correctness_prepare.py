"""Deferred-arm answer correctness: prepare evaluation of the deferred final-test arms. No judgment is made here.

    python extensions/deferred_correctness_prepare.py readback --request F --batch DIR --out-dir DIR
    python extensions/deferred_correctness_prepare.py build --request F --batch DIR --data DIR --decisions-md F \
        --protocol F --spec F --out-dir DIR

`supplement` returns reuse-settled correctness groups to masked review.
`readback` is the project's own fail-closed batch verification (`evaluate_final_test.verify_batch`)
applied to the deferred arms: read-only, no authorization record written or widened. `build` applies
existing reformulation judgments only under the established identity keys, writes masked Stage C
batches, and measures Stage B scopes. All outputs are write-once.
"""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import deferred_arms
import locations as L
import reformulation_study
from review_packets import csv_text

from biorag_repro.core.hashing import sha256_bytes, sha256_file
from biorag_repro.core.storage import read_project_json
from biorag_repro.evaluation import final_test, stage_c
from biorag_repro.evaluation.stage_a import item_digest
from biorag_repro.retrieval.models import ContextRecord

ARMS = deferred_arms.DEFERRED
OPEN_BOOK = ARMS[1:]
REPS = reformulation_study.REPRESENTATIONS
SCOPE_SEED = 20261202
PER_PUBLICATION = (1, 2, 4)  # proposed paired subsets; nested; none is selected
BATCH_SIZE = 50
SOURCE_INCONSISTENCY_ITEM = "q_fc2db90385b5416c827a24bb9313f8d2"
LEAKS = re.compile(
    r"closed_book|CLOSED_BOOK|_robustness|PDF_DOCLING|\bobs_[0-9a-f]{12}|\bdrv_[0-9a-f]{12}"
    r"|\brun_cb6|\bb_[0-9a-f]{24}|stage_b"
)


# ---- pure helpers (tested) -------------------------------------------------------------------


def consistent(pairs) -> dict[str, str]:
    """key -> status; keys with conflicting statuses are dropped, never chosen between."""
    seen: dict[str, set] = defaultdict(set)
    for key, status in pairs:
        if key:
            seen[key].add(status)
    return {k: v.pop() for k, v in seen.items() if len(v) == 1}


def apply_reuse(rows: list[dict], c: dict, b_exact: dict, b_content: dict, content: dict):
    """New rows. Only open Stage C groups and pending Stage B rows can change."""
    out = []
    for r in rows:
        r = dict(r)
        if r["stage_c_group"] and not r["stage_c_basis"] and r["stage_c_group"] in c:
            status = c[r["stage_c_group"]]
            r["stage_c_status"], r["stage_c_basis"] = status, "reused_reformulation_adjudication"
            r["stage_c_reason"] = "" if status == "correct" else "adjudicated_" + status
        if r["stage_b_status"] == "pending_review":
            key = content.get(r["stage_b_group"], "")
            if r["stage_b_group"] in b_exact:
                r["stage_b_status"] = b_exact[r["stage_b_group"]]
                r["stage_b_basis"] = "reused_reformulation_exact_context"
            elif key and key in b_content:
                r["stage_b_status"] = b_content[key]
                r["stage_b_basis"] = "reused_reformulation_identical_content"
        out.append(r)
    return out


def paired_subset(paper_of: dict[str, str], per_publication: int, seed: int = SCOPE_SEED) -> list:
    """The first k items of every publication in a seeded hash order. Reads identities only."""
    by_paper: dict[str, list[str]] = defaultdict(list)
    for item, paper in paper_of.items():
        by_paper[paper].append(item)
    return sorted(
        item
        for ids in by_paper.values()
        for item in sorted(ids, key=lambda i: sha256_bytes(f"{seed}:{i}".encode()))[
            :per_publication
        ]
    )


def batches(entries: list[dict], size: int = BATCH_SIZE, seed: int = SCOPE_SEED) -> list[list]:
    """Seeded item order, groups of one item kept together, an item never split across batches."""
    by_item: dict[str, list[dict]] = defaultdict(list)
    for e in entries:
        by_item[e["item_id"]].append(e)
    out: list[list] = [[]]
    for item in sorted(by_item, key=lambda i: sha256_bytes(f"{seed}:{i}".encode())):
        group = sorted(by_item[item], key=lambda e: sha256_bytes(f"{seed}:{e['group']}".encode()))
        if out[-1] and len(out[-1]) + len(group) > size:
            out.append([])
        out[-1] += group
    return out


def section(text: str, start: str) -> str:
    """One markdown section, verbatim, from the heading starting with `start` to the next peer."""
    lines = text.splitlines()
    first = next(i for i, x in enumerate(lines) if x.startswith(start))
    level = lines[first].split()[0]
    end = next(
        (i for i in range(first + 1, len(lines)) if lines[i].startswith(level + " ")), len(lines)
    )
    return "\n".join(lines[first:end]).strip()


# ---- read-back -------------------------------------------------------------------------------


def evaluation_inputs(request_path: Path, batch: Path):
    """The frozen request's inputs, scoped to the deferred arms, without `load` (which is bound to
    the confirmatory-only authorization). Used only to verify preserved bytes."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import evaluate_final_test as official
    import run_generation as generation

    request = json.loads(request_path.read_bytes())
    request["batch"] = str(batch)
    record = json.loads(Path(request["authorization"]).read_bytes())
    args = argparse.Namespace(
        phase="final_test",
        contexts=Path(request["contexts"]),
        contexts_sha256=request["contexts_sha256"],
        configs=Path(request["configs"]),
        prompt=Path(request["prompt"]),
        seeds=Path(request["seeds"]),
        published_context_root=Path(request["published_context_root"]),
    )
    package, plan, seeds, prompt = generation._load_inputs(args)

    class Deferred(official.Inputs):
        def in_scope(self, arm: str) -> bool:
            return arm in ARMS

    authorization = argparse.Namespace(
        run_id=record["run_id"], drive_manifest_sha256=record["drive_manifest_sha256"]
    )
    ctx = Deferred(request, authorization, None, {}, package, plan, seeds, prompt, "deferred")
    return official, ctx


def readback(args) -> None:
    official, ctx = evaluation_inputs(args.request, args.batch)
    results = official.verify_batch(ctx)
    counts = Counter(r.matrix_arm for r in results)
    if dict(counts) != deferred_arms.EXPECTED:
        raise SystemExit(f"unexpected deferred counts {dict(counts)}")
    value = {
        "check": "evaluate_final_test.verify_batch, scope = deferred arms",
        "drive_manifest_sha256": ctx.authorization.drive_manifest_sha256,
        "observations_read_back": len(results),
        "by_arm": dict(counts),
        "statuses": dict(Counter(r.status for r in results)),
        "parse_statuses": dict(Counter(r.parse_status for r in results)),
        "abstained": dict(Counter(str(r.abstained) for r in results)),
        "result": "pass",
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    reformulation_study.write_new(args.out_dir / "readback.json", reformulation_study.dump(value))
    print(json.dumps(value, indent=2))


# ---- build -----------------------------------------------------------------------------------


class Checks(list):
    def add(self, name: str, ok: bool, detail="") -> None:
        self.append({"check": name, "pass": bool(ok), "detail": detail})
        if not ok:
            raise SystemExit(f"check failed: {name} {detail}")


def reformulation_judgments(data: Path, items: dict, root: Path, contents: dict, checks: Checks):
    final = reformulation_study.read_csv(data / f"{L.REFORMULATION}/final_observations.csv")
    decisions = reformulation_study.read_csv(data / f"{L.REFORMULATION}/combined_decisions.csv")
    for line in (data / f"{L.REFORMULATION}/SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        path = data / f"{L.REFORMULATION}" / name.lstrip("*").strip()
        checks.add(f"{L.REFORMULATION} manifest {path.name}", sha256_file(path) == digest)
    approved = {d["group"]: d for d in decisions}
    # Only judgments the researcher approved in reformulation integration; rows that reused published ones are
    # already covered by the published records applied in deferred-arm batch extraction.
    c = {g: d["status"] for g, d in approved.items() if d["stage"] == "C"}
    b_rows = [r for r in final if r["stage_b_basis"] == "researcher_decision"]
    b_exact = consistent((r["stage_b_group"], r["stage_b_status"]) for r in b_rows)
    package = json.loads((data / "production/contexts_production.json").read_bytes())
    record = {(r["ext_id"], r["condition"]): r for r in package["records"]}
    pairs = []
    for r in b_rows:
        p = record[r["ext_id"], r["condition"]]
        if p["item_sha256"] != item_digest(items[r["item_id"]]):
            raise SystemExit(f"{r['item_id']}: reformulation context has another item digest")
        key = deferred_arms.content_key(
            r["item_id"],
            r["condition"],
            p["included_chunk_ids"],
            contents,
            sha256_bytes(p["context"].encode()),
        )
        pairs.append((key, r["stage_b_status"]))
    wordings = defaultdict(set)
    for r in final:
        if r["stage_c_group"] in c:
            wordings[r["stage_c_group"]].add(record[r["ext_id"], r["condition"]]["question"])
    return c, b_exact, consistent(pairs), approved, wordings


def content_keys(rows, contexts, contents) -> dict[str, str]:
    out = {}
    for r in rows:
        if r["stage_b_status"] == "pending_review":
            rec = contexts[r["arm"], r["item_id"], r["representation"]]
            out[r["stage_b_group"]] = deferred_arms.content_key(
                r["item_id"],
                r["representation"],
                r["included_chunk_ids"].split(),
                contents,
                sha256_bytes(rec["context"].encode()),
            )
    return out


def stage_c_cases(rows, items, results, checks: Checks):
    """Official masked queue entries (`final_test.stage_c_queue`) for the open groups, plus raw and
    parsed responses."""
    open_rows = {
        r["observation_key"]: r for r in rows if r["stage_c_group"] and not r["stage_c_basis"]
    }
    scores = [stage_c.score(items[results[k].item_id], results[k], "v2") for k in sorted(open_rows)]
    answers = {k: results[k].answer for k in open_rows}
    entries, mapping = final_test.stage_c_queue(scores, items, SCOPE_SEED, answers)
    out = []
    for e in entries:
        keys = mapping[e["handle"]]
        groups = {open_rows[k]["stage_c_group"] for k in keys}
        if len(groups) != 1:
            raise SystemExit("official queue key and adjudication group disagree")
        item = items[results[keys[0]].item_id]
        responses = sorted(
            {
                json.dumps(
                    {
                        "raw": results[k].raw_output,
                        "parsed_answer": results[k].answer,
                        "parse_status": results[k].parse_status,
                        "abstained": results[k].abstained,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
                for k in keys
            }
        )
        refs = list(
            dict.fromkeys(r["source_text"] for v in e["source_references"].values() for r in v)
        )
        out.append(
            {
                **e,
                "group": groups.pop(),
                "item_id": item.item_id,
                "observations": keys,
                "responses": [json.loads(x) for x in responses],
                "references": refs,
            }
        )
    expected = {r["stage_c_group"] for r in open_rows.values()}
    checks.add(
        "official queue reproduces the open adjudication groups one to one",
        len(out) == len(expected) and {e["group"] for e in out} == expected,
        f"{len(out)} entries, {len(open_rows)} observations",
    )
    return out


def render_case(packet: str, e: dict) -> str:
    lines = [
        f"## {packet}",
        "",
        f"**Question (exact wording):** {e['question']}",
        "",
        f"**Answer class:** {e['answer_class']}",
        "",
        f"**Frozen gold:** `{json.dumps(e['gold'], ensure_ascii=False)}`",
        "",
        "**Frozen source reference text:**",
        "",
        *[f"> {' '.join(t.split())}\n" for t in e["references"]],
        f"**Automatic reason:** `{e['automatic_reason']}` ({e['automatic_detail']})",
        "",
        f"**Scorer's reading:** `{json.dumps(e['interpreted'], ensure_ascii=False)}`",
        "",
    ]
    for i, r in enumerate(e["responses"], 1):
        lines += [
            f"**Response {i}, raw:**",
            "",
            "```",
            r["raw"],
            "```",
            "",
            (
                f"Parsed answer: `{json.dumps(r['parsed_answer'], ensure_ascii=False)}`; parse status "
                f"`{r['parse_status']}`; abstained `{r['abstained']}`"
            ),
            "",
        ]
    return "\n".join(lines)


def write_stage_c(out: Path, cases: list[dict], rubric: str, checks: Checks) -> list[dict]:
    reviewer = out / "stage_c_review"
    keys = out / "stage_c_key_unmasked_DO_NOT_UPLOAD"
    reviewer.mkdir()
    keys.mkdir()
    key_rows, inventory, n = [], [], 0
    for b, batch in enumerate(batches(cases), 1):
        folder = reviewer / f"batch_{b:02d}"
        folder.mkdir()
        body, template = [f"# Stage C correctness review, batch {b:02d}", ""], []
        for e in batch:
            n += 1
            packet = f"R14C-{n:04d}"
            body.append(render_case(packet, e))
            template.append(
                {"packet_id": packet, "group": e["group"], "status": "", "rationale": ""}
            )
            key_rows.append(
                {
                    "packet_id": packet,
                    "batch": b,
                    "group": e["group"],
                    "item_id": e["item_id"],
                    "observation_keys": " ".join(e["observations"]),
                }
            )
        text, sheet = "\n".join(body), csv_text(template)
        found = LEAKS.search(text + sheet)
        checks.add(
            f"batch {b:02d} has no arm, representation or record identifier",
            not found,
            found.group(0) if found else "",
        )
        files = {"cases.md": text, "decisions_template.csv": sheet, "RUBRIC.md": rubric}
        for name, data in files.items():
            reformulation_study.write_new(folder / name, data)
        reformulation_study.write_new(
            folder / "MANIFEST.sha256",
            "".join(f"{sha256_file(folder / name)}  {name}\n" for name in files),
        )
        inventory.append(
            {
                "batch": f"batch_{b:02d}",
                "cases": len(batch),
                "items": len({e["item_id"] for e in batch}),
                "cases_md_bytes": len(text.encode()),
            }
        )
    reformulation_study.write_new(keys / "stage_c_key_unmasked.csv", csv_text(key_rows))
    reformulation_study.write_new(reviewer / "batches.csv", csv_text(inventory))
    return inventory


def rubric_text(protocol: Path, spec: Path, decisions: Path) -> str:
    ledger = decisions.read_text(encoding="utf-8")
    return (
        "\n\n".join(
            [
                "# Stage C rubric (verbatim extracts of the existing rules; nothing added)",
                (
                    "Record `status` = `correct`, `incorrect`, or `non_evaluable` (only under C7, when the "
                    "accepted proposition is genuinely unclear) and a rationale citing the rule applied. "
                    "One decision per case. Judge against the question, gold and source references shown."
                ),
                section(protocol.read_text(encoding="utf-8"), "## 4. Stage C"),
                section(spec.read_text(encoding="utf-8"), "## 6."),
                section(ledger, "## 2026-11-05 — D2:"),
                section(ledger, "## 2026-11-05 — D3:"),
                section(ledger, "## 2026-11-05 — Pass 6:"),
                section(ledger, "## 2026-11-11 — S4:"),
            ]
        )
        + "\n"
    )


def workload(rows: list[dict]) -> list[dict]:
    out = []
    for arm in ARMS:
        for rep in REPS if arm != "closed_book" else ("",):
            a = [r for r in rows if r["arm"] == arm and r["representation"] == rep]
            open_c = [r for r in a if r["stage_c_group"] and not r["stage_c_basis"]]
            status = Counter(r["stage_c_status"] for r in a)
            pending = [r for r in a if r["stage_b_status"] == "pending_review"]
            b = Counter(r["stage_b_status"] for r in a)
            out.append(
                {
                    "arm": arm,
                    "representation": rep or "none",
                    "observations": len(a),
                    "correct": status["correct"],
                    "incorrect": status["incorrect"],
                    "correctness_open_observations": len(open_c),
                    "correctness_open_groups": len({r["stage_c_group"] for r in open_c}),
                    "correctness_non_evaluable_reused": status["non_evaluable"] - len(open_c),
                    "evidence_delivered": b["delivered"],
                    "evidence_not_delivered": b["not_delivered"],
                    "evidence_unresolved_reused": b["unresolved"],
                    "evidence_pending_observations": len(pending),
                    "evidence_pending_unique_contexts": len({r["stage_b_group"] for r in pending}),
                }
            )
    return out


def scope_table(rows: list[dict], chars: dict[str, int]):
    paper_of = {r["item_id"]: r["paper_id"] for r in rows}
    open_book = [r for r in rows if r["arm"] in OPEN_BOOK]
    everything = sorted(paper_of)
    scopes = [("complete", everything, OPEN_BOOK)]
    scopes += [("full_corpus_arm_only", everything, ("scope_robustness",))]
    scopes += [
        (f"paired_{k}_per_publication", paired_subset(paper_of, k), OPEN_BOOK)
        for k in PER_PUBLICATION
    ]
    table, members = [], []
    for name, ids, arms in scopes:
        chosen = set(ids)
        for arm in arms:
            for rep in REPS:
                a = [
                    r
                    for r in open_book
                    if r["arm"] == arm and r["representation"] == rep and r["item_id"] in chosen
                ]
                pending = {r["stage_b_group"] for r in a if r["stage_b_status"] == "pending_review"}
                table.append(
                    {
                        "scope": name,
                        "items": len(chosen),
                        "publications": len({paper_of[i] for i in chosen}),
                        "arm": arm,
                        "representation": rep,
                        "contexts": len(a),
                        "already_resolved": len(a)
                        - sum(r["stage_b_status"] == "pending_review" for r in a),
                        "pending_unique_contexts": len(pending),
                        "pending_context_characters": sum(chars[g] for g in pending),
                    }
                )
        if name.startswith("paired"):
            sizes = Counter(paper_of.values())
            taken = Counter(paper_of[i] for i in chosen)
            members += [
                {
                    "scope": name,
                    "item_id": i,
                    "paper_id": paper_of[i],
                    "publication_items": sizes[paper_of[i]],
                    "sampled_items": taken[paper_of[i]],
                    "weight": sizes[paper_of[i]] / taken[paper_of[i]],
                }
                for i in ids
            ]
    return table, members


def paper_identifiability(rows, contexts, root: Path) -> dict:
    """Is "from the item's own publication" decidable for every full-corpus context? Coverage only:
    no wrong-paper count is computed before the evidence scope is chosen."""
    canonical = {}
    for path in (root / "corpus/derived/phase5/chunk_set").glob("*.json"):
        if path.name.endswith(".build.json"):
            continue
        cs = json.loads(path.read_bytes())
        lines = (root / cs["chunks"]["logical_ref"]).read_text(encoding="utf-8").splitlines()
        for cid, line in zip(cs["chunk_ids"], lines, strict=True):
            canonical[cid] = json.loads(line)["input"]["canonical"]["artifact_id"]
    own: dict[tuple, set] = defaultdict(set)
    for (arm, _, rep), rec in contexts.items():
        if arm == "confirmatory":  # publication-scoped retrieval: every chunk is the item's paper's
            value = read_project_json(
                root / rec["context_record"]["logical_ref"],
                rec["context_record"]["sha256"],
                ContextRecord,
            )
            own[rec["paper_id"], rep] |= {canonical[c] for c in value.included_chunk_ids}
    full = [r for r in rows if r["arm"] == "scope_robustness"]
    return {
        "full_corpus_contexts": len(full),
        "contexts_with_one_known_own_publication_document": sum(
            len(own[r["paper_id"], r["representation"]]) == 1 for r in full
        ),
        "included_chunks_without_a_document_record": sum(
            c not in canonical for r in full for c in r["included_chunk_ids"].split()
        ),
        "documents_claimed_by_two_publications": sum(
            n > 1 for n in Counter(d for v in own.values() for d in v).values()
        ),
    }


def build(args) -> None:
    checks = Checks()
    data = args.data
    old, new = data / f"{L.DEFERRED_BATCH}/eval", args.out_dir / "revalidation"
    names = sorted(str(p.relative_to(old)) for p in old.rglob("*") if p.is_file())
    checks.add(
        "revalidation holds the same files as deferred-arm batch extraction",
        names == sorted(str(p.relative_to(new)) for p in new.rglob("*") if p.is_file()),
        f"{len(names)} files",
    )
    for name in names:
        checks.add(
            f"deferred-arm batch extraction file reproduced byte for byte: {name}",
            sha256_file(old / name) == sha256_file(new / name),
        )
    read = json.loads((args.out_dir / "validation/readback.json").read_bytes())
    checks.add(
        "batch read-back of the deferred arms passed",
        read["result"] == "pass" and read["observations_read_back"] == 2745,
    )

    official, ctx = evaluation_inputs(args.request, args.batch)
    request = ctx.request
    root = Path(request["published_context_root"])
    items_path = Path(request["data_root"]) / "benchmark/releases/benchmark_v1/items.jsonl"
    checks.add(
        "frozen items", sha256_file(items_path) == reformulation_study.BENCHMARK_ITEMS_SHA256
    )
    items = {}
    for line in items_path.read_text(encoding="utf-8").splitlines():
        value = json.loads(line)
        items[value["item_id"]] = deferred_arms.BenchmarkItem.model_validate(value)
    contexts = {(r["matrix_arm"], r["item_id"], r["condition"]): r for r in ctx.package["records"]}
    results = {}
    for planned in ctx.plan:
        if planned.record["matrix_arm"] in ARMS:
            stored = json.loads((args.batch / "results" / f"{planned.key}.json").read_bytes())
            results[planned.key] = official.GenerationResult.model_validate(
                stored["generation_result"]
            )
    rows = reformulation_study.read_csv(new / "observations.csv")
    checks.add(
        "2,745 observations, same identities as the batch",
        len(rows) == 2745 and {r["observation_key"] for r in rows} == set(results),
    )
    checks.add(
        "every generated question is the frozen wording",
        all(
            contexts[r["arm"], r["item_id"], r["representation"] or "CLOSED_BOOK"]["question"]
            == items[r["item_id"]].question
            for r in rows
        ),
    )

    contents = deferred_arms.chunk_contents(root)
    c, b_exact, b_content, approved, wordings = reformulation_judgments(
        data, items, root, contents, checks
    )
    keys = content_keys(rows, contexts, contents)
    updated = apply_reuse(rows, c, b_exact, b_content, keys)
    reuse = []
    for before, after in zip(rows, updated, strict=True):
        for stage, basis, group in (
            ("C", "stage_c_basis", "stage_c_group"),
            ("B", "stage_b_basis", "stage_b_group"),
        ):
            if before[basis] != after[basis]:
                d = approved.get(after[group]) if stage == "C" else None
                reuse.append(
                    {
                        "stage": stage,
                        "observation_key": after["observation_key"],
                        "arm": after["arm"],
                        "item_id": after["item_id"],
                        "representation": after["representation"],
                        "group": after[group],
                        "basis": after[basis],
                        "status": after[f"stage_{stage.lower()}_status"],
                        "original_rationale": d["rationale"] if d else "",
                        "wordings_seen_by_original_judgment": " || ".join(
                            sorted(wordings[after[group]])
                        )
                        if d
                        else "",
                        "frozen_question_among_them": items[after["item_id"]].question
                        in wordings[after[group]]
                        if d
                        else "",
                    }
                )
    checks.add(
        "reuse changed only open or pending rows",
        all(
            x["stage_c_basis"] in ("", y["stage_c_basis"])
            and (
                x["stage_b_status"] == "pending_review"
                or x["stage_b_status"] == y["stage_b_status"]
            )
            for x, y in zip(rows, updated, strict=True)
        ),
    )

    cases = stage_c_cases(updated, items, results, checks)
    rubric = rubric_text(args.protocol, args.spec, args.decisions_md)
    (args.out_dir / "inventory").mkdir()
    batch_list = write_stage_c(args.out_dir, cases, rubric, checks)

    chars = {
        r["stage_b_group"]: len(contexts[r["arm"], r["item_id"], r["representation"]]["context"])
        for r in updated
        if r["arm"] in OPEN_BOOK
    }
    table, members = scope_table(updated, chars)
    identifiable = paper_identifiability(updated, contexts, root)
    inventory = args.out_dir / "inventory"
    scope_dir = args.out_dir / "stage_b_scope"
    scope_dir.mkdir()
    load = workload(updated)
    reformulation_study.write_new(inventory / "observations_unmasked.csv", csv_text(updated))
    reformulation_study.write_new(inventory / "workload_by_arm_representation.csv", csv_text(load))
    reformulation_study.write_new(
        inventory / "reformulation_reuse.csv", csv_text(reuse or [{"stage": ""}])
    )
    reformulation_study.write_new(scope_dir / "scope_workloads.csv", csv_text(table))
    reformulation_study.write_new(scope_dir / "proposed_paired_subsets.csv", csv_text(members))
    pending_b = {r["stage_b_group"] for r in updated if r["stage_b_status"] == "pending_review"}
    summary = {
        "stage_c_open_groups": len(cases),
        "stage_c_open_observations": sum(len(e["observations"]) for e in cases),
        "stage_b_pending_unique_contexts": len(pending_b),
        "reformulation_reuse_observations": dict(
            Counter(f"{r['stage']}:{r['basis']}" for r in reuse)
        ),
        "reformulation_reuse_groups": {
            s: len({r["group"] for r in reuse if r["stage"] == s}) for s in "BC"
        },
        "source_inconsistency_item": {
            "item_id": SOURCE_INCONSISTENCY_ITEM,
            "observations": sum(r["item_id"] == SOURCE_INCONSISTENCY_ITEM for r in updated),
            "open_stage_c_groups": sum(e["item_id"] == SOURCE_INCONSISTENCY_ITEM for e in cases),
        },
        "wrong_paper_identifiability": identifiable,
        "batches": batch_list,
    }
    reformulation_study.write_new(inventory / "summary.json", reformulation_study.dump(summary))
    outputs = sorted(
        p
        for d in (
            "inventory",
            "stage_c_review",
            "stage_b_scope",
            "stage_c_key_unmasked_DO_NOT_UPLOAD",
        )
        for p in (args.out_dir / d).rglob("*")
        if p.is_file()
    )
    receipt = {
        "all_pass": all(x["pass"] for x in checks),
        "checks": checks,
        "inputs": {
            str(p): sha256_file(p)
            for p in (
                data / f"{L.REFORMULATION}/combined_decisions.csv",
                data / f"{L.REFORMULATION}/final_observations.csv",
                data / "production/contexts_production.json",
                old / "observations.csv",
                args.protocol,
                args.spec,
                args.decisions_md,
            )
        },
        "outputs": {str(p.relative_to(args.out_dir)): sha256_file(p) for p in outputs},
    }
    reformulation_study.write_new(
        args.out_dir / "validation/receipt.json", reformulation_study.dump(receipt)
    )
    print(json.dumps(summary, indent=2))
    print(csv_text(load))
    print(csv_text(table))


# ---- supplement ------------------------------------------------------------------------------


def supplement(args) -> None:
    """Return the correctness groups settled by reformulation reuse to masked review. Reads the Pass
    14 inventory; the reuse records stay as they are."""
    checks = Checks()
    inventory = args.deferred_correctness_prepare / "inventory/observations_unmasked.csv"
    receipt = json.loads(
        (args.deferred_correctness_prepare / "validation/receipt.json").read_bytes()
    )
    checks.add(
        "inventory unchanged since deferred correctness",
        sha256_file(inventory) == receipt["outputs"]["inventory/observations_unmasked.csv"],
    )
    reused = [
        {**r, "stage_c_basis": ""}
        for r in reformulation_study.read_csv(inventory)
        if r["stage_c_basis"] == "reused_reformulation_adjudication"
    ]
    official, ctx = evaluation_inputs(args.request, args.batch)
    items_path = Path(ctx.request["data_root"]) / "benchmark/releases/benchmark_v1/items.jsonl"
    checks.add(
        "frozen items", sha256_file(items_path) == reformulation_study.BENCHMARK_ITEMS_SHA256
    )
    items = {}
    for line in items_path.read_text(encoding="utf-8").splitlines():
        value = json.loads(line)
        items[value["item_id"]] = deferred_arms.BenchmarkItem.model_validate(value)
    results = {}
    for r in reused:
        stored = args.batch / "results" / f"{r['observation_key']}.json"
        results[r["observation_key"]] = official.GenerationResult.model_validate(
            json.loads(stored.read_bytes())["generation_result"]
        )
    cases = stage_c_cases(reused, items, results, checks)
    checks.add(
        "each case shows the frozen question",
        all(e["question"] == items[e["item_id"]].question for e in cases),
    )
    earlier = {
        r["group"]
        for p in (args.deferred_correctness_prepare / "stage_c_review").glob(
            "batch_*/decisions_template.csv"
        )
        for r in reformulation_study.read_csv(p)
    }
    checks.add("no overlap with batches 01-05", not earlier & {e["group"] for e in cases})

    folder = args.out_dir / "stage_c_supplement"
    keys = args.out_dir / "key_unmasked_DO_NOT_UPLOAD"
    folder.mkdir(parents=True)
    keys.mkdir()
    body, template, key_rows = ["# Stage C correctness review, supplementary batch S1", ""], [], []
    ordered = sorted(cases, key=lambda e: sha256_bytes(f"{SCOPE_SEED}:S1:{e['group']}".encode()))
    for n, e in enumerate(ordered, 1):
        # A fresh token: the adjudication group id also names the earlier decision's record.
        packet, token = f"R14S-{n:04d}", "s_" + sha256_bytes(f"S1:{e['group']}".encode())[:24]
        body.append(render_case(packet, e))
        template.append({"packet_id": packet, "group": token, "status": "", "rationale": ""})
        key_rows.append(
            {
                "packet_id": packet,
                "token": token,
                "group": e["group"],
                "item_id": e["item_id"],
                "observation_keys": " ".join(e["observations"]),
            }
        )
    text, sheet = "\n".join(body), csv_text(template)
    found = LEAKS.search(text + sheet)
    checks.add(
        "no arm, representation or record identifier", not found, found.group(0) if found else ""
    )
    rubric = (args.deferred_correctness_prepare / "stage_c_review/batch_01/RUBRIC.md").read_text(
        encoding="utf-8"
    )
    files = {"cases.md": text, "decisions_template.csv": sheet, "RUBRIC.md": rubric}
    for name, data in files.items():
        reformulation_study.write_new(folder / name, data)
    reformulation_study.write_new(
        folder / "MANIFEST.sha256",
        "".join(f"{sha256_file(folder / name)}  {name}\n" for name in files),
    )
    reformulation_study.write_new(keys / "supplement_key_unmasked.csv", csv_text(key_rows))
    value = {
        "all_pass": all(x["pass"] for x in checks),
        "checks": checks,
        "cases": len(cases),
        "open_groups_after_return": len(earlier) + len(cases),
    }
    reformulation_study.write_new(
        args.out_dir / "supplement_receipt.json", reformulation_study.dump(value)
    )
    print(json.dumps(value, indent=2))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name, function, flags in (
        ("readback", readback, ("request", "batch", "out-dir")),
        (
            "build",
            build,
            ("request", "batch", "data", "decisions-md", "protocol", "spec", "out-dir"),
        ),
        ("supplement", supplement, ("request", "batch", f"{L.DEFERRED}", "out-dir")),
    ):
        p = sub.add_parser(name)
        p.set_defaults(function=function)
        for flag in flags:
            p.add_argument(f"--{flag}", type=Path, required=True)
    args = parser.parse_args(argv)
    args.function(args)


if __name__ == "__main__":
    main()
