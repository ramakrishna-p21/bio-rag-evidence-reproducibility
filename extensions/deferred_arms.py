"""Prepare evaluation of the deferred final-test arms (closed-book, dense, 192-token, full-corpus).

    python extensions/deferred_arms.py prepare --batch DIR --contexts F --items F --published DIR \
        --published-context-root DIR --out-dir DIR

Reads the sealed batch, the frozen contexts and the published Stage A/B/C records; writes only new
files. Frozen scoring (`reformulation_study.evaluate_one`) is applied unchanged. Reuse is valid only for:
Stage A = same item and representation; Stage B = same item, representation, included chunks and
exact context text; Stage C = same decision key (item, rules, reason, reading, normalized answer).
Chunk inclusion alone never settles Stage B. The confirmatory arm is scored in memory only, as a
check that this path reproduces the published Stage C statuses.
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from reformulation_study import (
    BENCHMARK_ITEMS_SHA256,
    SEED,
    evaluate_one,
    evidence_key,
    published_adjudications,
    published_stage_b,
    suggest,
    write_new,
)
from review_packets import blocks, csv_text, highlight, reference

from biorag_repro.benchmark.models import BenchmarkItem
from biorag_repro.core.hashing import canonical_json_bytes, sha256_bytes, sha256_file
from biorag_repro.core.storage import read_project_json
from biorag_repro.retrieval.models import ContextRecord

CONTEXTS_SHA256 = "fdda013796f0fd36e2bf130ac360c39250c7dc1190f84889ec558f83c7942e17"
PART = 200  # Stage B contexts per packet file
DEFERRED = ("closed_book", "dense_robustness", "chunk_robustness", "scope_robustness")
EXPECTED = {
    "closed_book": 915,
    "dense_robustness": 610,
    "chunk_robustness": 610,
    "scope_robustness": 610,
}


def load_results(batch: Path) -> dict[tuple, dict]:
    out = {}
    for path in batch.glob("results/*.json"):
        g = json.loads(path.read_bytes())
        res = g["generation_result"]
        key = (
            res["matrix_arm"],
            res["item_id"],
            res["representation_or_condition"],
            res["repeat_index"],
        )
        if key in out:
            raise SystemExit(f"duplicate observation {key}")
        out[key] = {
            **res,
            "included_chunk_ids": g["included_chunk_ids"],
            "context_sha256": g["context_sha256"],
        }
    return out


def published_stage_a(root: Path) -> dict[tuple, str]:
    found = {}
    for path in (root / "evaluation/stage_a/stage_a_judgment").glob("*.json"):
        if path.name.endswith(".build.json"):
            continue
        v = json.loads(path.read_bytes())
        found[v["item_id"], v["representation"]] = v["label"]
    return found


def chunk_contents(root: Path) -> dict[str, str]:
    """chunk id -> hash of its content without the arm's configuration (same text, same source)."""
    out = {}
    for path in sorted((root / "corpus/derived/phase5/chunk_set").glob("*.json")):
        if path.name.endswith(".build.json"):
            continue
        cs = json.loads(path.read_bytes())
        lines = (root / cs["chunks"]["logical_ref"]).read_text(encoding="utf-8").splitlines()
        if len(lines) != len(cs["chunk_ids"]):
            raise SystemExit(f"{path.name}: chunk count differs from chunk ids")
        for cid, line in zip(cs["chunk_ids"], lines, strict=True):
            c = json.loads(line)
            c.pop("configuration")
            out[cid] = sha256_bytes(canonical_json_bytes(c))
    return out


def content_key(item_id, representation, included, contents, text_sha) -> str:
    if any(c not in contents for c in included):
        return ""  # chunk records not available: no content-level reuse
    return sha256_bytes(
        canonical_json_bytes([item_id, representation, [contents[c] for c in included], text_sha])
    )


def published_content_reuse(published: Path, root: Path, contents: dict) -> dict[str, str]:
    seen: dict[str, set] = {}
    for path in (published / "evaluation/stage_b/stage_b_judgment").glob("*.json"):
        if path.name.endswith(".build.json"):
            continue
        j = json.loads(path.read_bytes())
        ref = j["context"]
        v = read_project_json(root / ref["logical_ref"], ref["sha256"], ContextRecord)
        k = content_key(
            j["item_id"],
            v.representation,
            v.included_chunk_ids,
            contents,
            sha256_bytes(v.exact_context.encode()),
        )
        if k:
            seen.setdefault(k, set()).add(j["status"])
    return {k: v.pop() for k, v in seen.items() if len(v) == 1}


def prepare(args) -> None:
    if sha256_file(args.contexts) != CONTEXTS_SHA256:
        raise SystemExit("contexts.json is not the frozen file")
    if sha256_file(args.items) != BENCHMARK_ITEMS_SHA256:
        raise SystemExit("items.jsonl is not the frozen release")
    raw_items = [json.loads(x) for x in args.items.read_text(encoding="utf-8").splitlines()]
    raw = {i["item_id"]: i for i in raw_items}
    items = {i["item_id"]: BenchmarkItem.model_validate(i) for i in raw_items}
    records = {
        (r["matrix_arm"], r["item_id"], r["condition"]): r
        for r in json.loads(args.contexts.read_bytes())["records"]
    }
    results = load_results(args.batch)
    stage_a = published_stage_a(args.published)
    reuse_b, judged = published_stage_b(args.published, args.published_context_root)
    prior = published_adjudications(args.published)
    contents = chunk_contents(args.published_context_root)
    reuse_content = published_content_reuse(args.published, args.published_context_root, contents)

    # check: the scoring and reuse path reproduces the published confirmatory Stage C
    official = {}
    for p in (args.published / "evaluation/stage_c/stage_c_score").glob("*.json"):
        v = json.loads(p.read_bytes())
        if v["basis"] == "reviewer" or v["observation_key"] not in official:
            official[v["observation_key"]] = v[
                "status"
            ]  # a reviewer score supersedes the automatic one
    agree = total = 0
    for (arm, item_id, cond, rep), res in results.items():
        if arm != "confirmatory":
            continue
        status, _, group = evaluate_one(items[item_id], res)
        if group in prior:
            status = prior[group]["status"]
        total += 1
        agree += official.get(res["observation_key"]) == status
    print(f"confirmatory check: {agree}/{total} Stage C statuses reproduced")
    if agree != total or total != 1830:
        raise SystemExit("scoring path does not reproduce the published confirmatory statuses")

    rows = []
    for (arm, item_id, cond, rep), res in sorted(results.items()):
        if arm not in DEFERRED:
            continue
        item = items[item_id]
        rec = records.get((arm, item_id, cond))
        if rec is None:
            raise SystemExit(f"no frozen context for {arm} {item_id} {cond}")
        retrieval = arm != "closed_book"
        if retrieval:
            text_sha = sha256_bytes(rec["context"].encode())
            if res["context_sha256"] not in (text_sha, rec["context_sha256"]):
                raise SystemExit(f"{item_id}: result generated from another context")
        status, reason, group = evaluate_one(item, res)
        basis = "deterministic" if status in ("correct", "incorrect") else ""
        if group in prior:
            status = prior[group]["status"]
            reason = "" if status == "correct" else "adjudicated_incorrect"
            basis = "reused_adjudication"
        bkey = bstatus = bbasis = bsug = ""
        included = []
        if retrieval:
            ref = rec["context_record"]
            cr = read_project_json(
                args.published_context_root / ref["logical_ref"], ref["sha256"], ContextRecord
            )
            if sha256_bytes(cr.exact_context.encode()) != text_sha or cr.representation != cond:
                raise SystemExit(f"{item_id}: context record differs from the frozen context")
            included = list(cr.included_chunk_ids)
            bkey = evidence_key(item_id, cond, included, text_sha)
            ckey_ = content_key(item_id, cond, included, contents, text_sha)
            if bkey in reuse_b:
                bstatus, bbasis = reuse_b[bkey], "reused_exact_context"
            elif (
                ckey_ and ckey_ in reuse_content
            ):  # same text and same source chunks under another arm's ids
                bstatus, bbasis = reuse_content[ckey_], "reused_identical_content"
            else:
                bstatus, bbasis = "pending_review", ""
            if not bbasis:
                bsug = suggest(set(included), judged.get((item_id, cond), []))
        rows.append(
            {
                "arm": arm,
                "item_id": item_id,
                "paper_id": item.paper_id,
                "answer_class": item.answer_class,
                "representation": cond if retrieval else "",
                "repeat": rep,
                "observation_key": res["observation_key"],
                "stage_a_label": stage_a.get((item_id, cond), "") if retrieval else "",
                "stage_a_basis": "reused_item_representation" if retrieval else "",
                "stage_b_group": bkey,
                "stage_b_status": bstatus,
                "stage_b_basis": bbasis,
                "stage_b_suggestion": bsug,
                "stage_c_group": group,
                "stage_c_status": status,
                "stage_c_basis": basis,
                "stage_c_reason": reason,
                "answer": json.dumps(res.get("answer"), ensure_ascii=False),
                "included_chunk_ids": " ".join(included),
            }
        )
    counts = Counter(r["arm"] for r in rows)
    if dict(counts) != EXPECTED:
        raise SystemExit(f"observation counts differ from the deferred set: {dict(counts)}")

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    write_new(out / "observations.csv", csv_text(rows))

    # Stage B: one masked entry per distinct pending context, seeded order, no answers
    pending: dict[str, dict] = {}
    for r in rows:
        if r["stage_b_status"] == "pending_review":
            g = pending.setdefault(r["stage_b_group"], {"rows": [], **r})
            g["rows"].append(r)
    order = sorted(pending)
    random.Random(SEED).shuffle(order)
    header = [
        "# Stage B review (deferred arms)",
        "",
        "Decide per context: delivered / not_delivered / unresolved, from the context alone.",
        "⟦ ⟧ marks verbatim sentences of the item's own source passage (a pointer, not a verdict).",
        "Check every highlighted span against the requirement and read the rest for conflicting or",
        "qualifying text. Entries are in seeded random order; no answers are shown.",
        "",
    ]
    lines: list[str] = []
    parts: list[list[str]] = []
    decisions, key = [], []
    for n, group in enumerate(order, 1):
        g = pending[group]
        item = raw[g["item_id"]]
        rec = records[g["arm"], g["item_id"], g["representation"]]
        shown = []
        for i, (_, text) in enumerate(
            blocks(
                {"context": rec["context"], "included_chunk_ids": g["included_chunk_ids"].split()}
            ),
            1,
        ):
            mark, hits = highlight(text, item, g["representation"])
            shown.append(f"#### passage {i}, {hits} highlight(s)\n\n{mark}")
        if (n - 1) % PART == 0:
            parts.append([])
            lines = parts[-1]
        lines += [
            f"## B{n:04d}",
            "",
            f"**Question:** {item['question']}",
            "",
            f"**Requirement:** {reference(item)}",
            "",
            *shown,
            "",
        ]
        decisions.append({"packet_id": f"B{n:04d}", "group": group, "status": "", "note": ""})
        key.append(
            {
                "packet_id": f"B{n:04d}",
                "group": group,
                "item_id": g["item_id"],
                "arms": " ".join(sorted({x["arm"] for x in g["rows"]})),
                "representation": g["representation"],
                "observations": len(g["rows"]),
                "suggestion": g["stage_b_suggestion"],
            }
        )
    (out / "stage_b_packets").mkdir()
    for i, part in enumerate(parts, 1):
        write_new(out / "stage_b_packets" / f"part_{i:02d}.md", "\n".join([*header, *part]))
    write_new(out / "stage_b_decisions_template.csv", csv_text(decisions or [{"group": ""}]))
    write_new(out / "stage_b_key_unmasked.csv", csv_text(key or [{"group": ""}]))

    # Stage C: one case per unresolved adjudication group, answers only (no arm, no context)
    queue: dict[str, dict] = {}
    for r in rows:
        if r["stage_c_group"] and r["stage_c_basis"] == "":
            q = queue.setdefault(
                r["stage_c_group"],
                {
                    "item_id": r["item_id"],
                    "answers": Counter(),
                    "arms": Counter(),
                    "reason": r["stage_c_reason"],
                },
            )
            q["answers"][r["answer"]] += 1
            q["arms"][r["arm"]] += 1
    cases, ckey = [], []
    for n, group in enumerate(sorted(queue, key=lambda g: sha256_bytes(f"{SEED}:{g}".encode())), 1):
        q = queue[group]
        item = raw[q["item_id"]]
        cases.append(
            {
                "packet_id": f"C{n:04d}",
                "group": group,
                "question": item["question"],
                "answer_class": item["answer_class"],
                "frozen_reference": reference(item),
                "automatic_reason": q["reason"],
                "answers": " || ".join(sorted(q["answers"])),
                "status": "",
                "rationale": "",
            }
        )
        ckey.append(
            {
                "packet_id": f"C{n:04d}",
                "group": group,
                "item_id": q["item_id"],
                **{f"n_{a}": q["arms"].get(a, 0) for a in DEFERRED},
            }
        )
    write_new(out / "stage_c_review_cases.csv", csv_text(cases or [{"group": ""}]))
    write_new(out / "stage_c_key_unmasked.csv", csv_text(ckey or [{"group": ""}]))

    # counts per configuration
    summary = {}
    for arm in DEFERRED:
        a = [r for r in rows if r["arm"] == arm]
        c = Counter((r["stage_c_status"], r["stage_c_basis"]) for r in a)
        pend = {r["stage_b_group"] for r in a if r["stage_b_status"] == "pending_review"}
        summary[arm] = {
            "observations": len(a),
            "stage_a_reused": sum(r["stage_a_basis"] != "" for r in a),
            "stage_b_rows_reused": dict(
                Counter(r["stage_b_basis"] for r in a if r["stage_b_basis"])
            ),
            "stage_b_rows_pending": sum(r["stage_b_status"] == "pending_review" for r in a),
            "stage_b_distinct_contexts_pending": len(pend),
            "stage_b_status_of_reused": dict(
                Counter(r["stage_b_status"] for r in a if r["stage_b_basis"])
            ),
            "stage_b_suggestions_not_applied": sum(r["stage_b_suggestion"] != "" for r in a),
            "stage_c_deterministic": {s: n for (s, b), n in c.items() if b == "deterministic"},
            "stage_c_reused_adjudication": {
                s: n for (s, b), n in c.items() if b == "reused_adjudication"
            },
            "stage_c_rows_unresolved": sum(
                1 for r in a if r["stage_c_group"] and r["stage_c_basis"] == ""
            ),
            "stage_c_groups_unresolved": len(
                {r["stage_c_group"] for r in a if r["stage_c_group"] and r["stage_c_basis"] == ""}
            ),
            "stage_c_missing_or_other": {
                s: n for (s, b), n in c.items() if b == "" and s not in ("non_evaluable",)
            },
        }
    summary["_total"] = {
        "observations": len(rows),
        "stage_b_distinct_contexts_pending_union": len(pending),
        "stage_c_groups_unresolved_union": len(queue),
    }
    write_new(out / "counts.json", json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.set_defaults(function=prepare)
    for flag in ("batch", "contexts", "items", "published", "published-context-root", "out-dir"):
        p.add_argument(f"--{flag}", type=Path, required=True)
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
