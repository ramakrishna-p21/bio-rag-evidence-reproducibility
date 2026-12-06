"""Researcher review packets and review-time extrapolation for the extension.

    python extensions/review_packets.py packets --candidates acceptance.csv --contexts contexts.json \
        --rows rows.csv --items items.jsonl --out-dir DIR [--stage-b RECORDS --published-root ROOT]
    python extensions/review_packets.py stage-b --contexts contexts.json --items items.jsonl --out-dir DIR \
        [--stage-b-per-question 10|20|30] [--stage-b RECORDS --published-root ROOT] [--decided CSV]
    python extensions/review_packets.py stage-c --contexts contexts.json --rows rows.csv --items items.jsonl \
        --out-dir DIR
    python extensions/review_packets.py extrapolate --candidates-min M --candidate-n N --contexts-min M --context-n N

Stage B packets are built from contexts and frozen items only: no generated answer and no
correctness outcome is read for them. Samples are stratified and reproducible (fixed seed).
Highlights and earlier citations are aids; nothing is accepted because of them.
"""

import argparse
import csv
import io
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from reformulation_study import (
    SEED,
    evidence_key,
    published_stage_b,
    sha256_bytes,
    stage_b_subset,
    write_new,
)

SENTENCE = re.compile(r"(?<=[.!?])\s+")


def stratified(units: list, strata, n: int) -> list:
    """Round-robin over strata in seeded order, seeded order within each stratum."""
    rng = random.Random(SEED)
    cells: dict = defaultdict(list)
    for u in sorted(units, key=lambda u: json.dumps(u, sort_keys=True, default=str)):
        cells[strata(u)].append(u)
    order = sorted(cells)
    rng.shuffle(order)
    for c in cells.values():
        rng.shuffle(c)
    out = []
    while len(out) < n and any(cells.values()):
        for k in order:
            if cells[k] and len(out) < n:
                out.append(cells[k].pop())
    return out


def csv_text(rows: list[dict]) -> str:
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def reference(item: dict) -> str:
    gold = {k: v for k, v in item["gold"].items() if v not in (None, "")}
    parts = [f"gold: {json.dumps(gold, ensure_ascii=False)}"]
    for s in item["evidence_sets"]:
        parts.append("MSE: " + "; ".join(f"{c['role']}={c['text']}" for c in s["components"]))
    return " | ".join(parts)


def squash(text: str) -> str:
    return " ".join(text.split())


def highlight(context: str, item: dict, condition: str) -> tuple[str, int]:
    """Mark verbatim sentences of the item's own source passages (a pointer, not a verdict)."""
    refs = item["jats_refs"] if condition == "JATS" else item["pdf_refs"]
    marked, hits = context, 0
    for ref in refs:
        for sentence in SENTENCE.split(squash(ref["source_text"])):
            if len(sentence) >= 40 and sentence in squash(marked):
                pattern = r"\s+".join(map(re.escape, sentence.split()))
                marked, k = re.subn(pattern, lambda m: f"⟦{m.group(0)}⟧", marked, count=1)
                hits += k
    return marked, hits


def blocks(record: dict) -> list[tuple[str, str]]:
    parts = re.findall(r"\[evidence\]\n.*?\n\[/evidence\]", record["context"], flags=re.DOTALL)
    ids = record["included_chunk_ids"]
    return (
        list(zip(ids, parts, strict=True)) if len(parts) == len(ids) else [("", record["context"])]
    )


def packets(args) -> None:
    items = {}
    for line in args.items.read_text(encoding="utf-8").splitlines():
        value = json.loads(line)
        items[value["item_id"]] = value
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    with open(args.candidates, encoding="utf-8-sig", newline="") as handle:
        cands = list(csv.DictReader(handle))
    pick = stratified(cands, lambda c: c["item_id"], 20)
    write_new(
        out / "review_candidates_20.csv",
        csv_text(
            [
                {
                    "sample": f"R{i:02d}",
                    "item_id": c["item_id"],
                    "n": c["n"],
                    "original": c["original"],
                    "candidate": c["candidate"],
                    "screen_flags": c["flags"],
                    "frozen_reference": reference(items[c["item_id"]]),
                    "decision": "",
                    "reason": "",
                    "minutes": "",
                }
                for i, c in enumerate(pick, 1)
            ]
        ),
    )

    package = json.loads(args.contexts.read_bytes())
    judged = published_stage_b(args.stage_b, args.published_root)[1] if args.stage_b else {}
    groups = {}
    for r in package["records"]:
        if r["variant"] == "rewrite":
            key = evidence_key(
                r["item_id"], r["condition"], r["included_chunk_ids"], r["context_sha256"]
            )
            groups.setdefault(key, {**r, "group": key})
    pick = stratified(list(groups.values()), lambda g: (g["item_id"], g["condition"]), 20)
    lines = [
        "# Stage B timed review: 20 contexts",
        "",
        "Decide per context: delivered / not_delivered / unclear, from the context alone.",
        "⟦ ⟧ marks verbatim sentences of the item's own source passage; [PRIOR CITED] marks a chunk",
        "cited by an earlier published judgment. Neither is a decision. Check every highlighted",
        "span against the MSE, and read the rest for conflicting or qualifying text.",
        "",
    ]
    decisions = []
    for i, g in enumerate(pick, 1):
        item = items[g["item_id"]]
        cited = set().union(
            *[c for st, c, _ in judged.get((g["item_id"], g["condition"]), []) if st == "delivered"]
        )
        shown = []
        for cid, text in blocks(g):
            mark, hits = highlight(text, item, g["condition"])
            tag = " [PRIOR CITED]" if cid in cited else ""
            shown.append(
                f"#### chunk {cid[:12] or '(whole context)'}{tag}, {hits} highlight(s)\n\n{mark}"
            )
        lines += [
            f"## B{i:02d} ({g['condition']}) tokens {g['context_tokens']}",
            "",
            f"**Question:** {item['question']}",
            "",
            f"**Requirement:** {reference(item)}",
            "",
            *shown,
            "",
        ]
        decisions.append(
            {"sample": f"B{i:02d}", "group": g["group"], "status": "", "note": "", "minutes": ""}
        )
    write_new(out / "review_stage_b_20.md", "\n".join(lines))
    write_new(out / "review_stage_b_20_decisions.csv", csv_text(decisions))

    with open(args.rows, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    queue: dict[str, dict] = {}
    for r in rows:
        if r["stage_c_group"] and not r.get("stage_c_basis"):
            q = queue.setdefault(r["stage_c_group"], {"item_id": r["item_id"], "answers": set()})
            q["answers"].add(r["answer"])
    cases = []
    for i, (group, q) in enumerate(sorted(queue.items()), 1):
        item = items[q["item_id"]]
        cases.append(
            {
                "sample": f"C{i:02d}",
                "group": group,
                "question": item["question"],
                "answer_class": item["answer_class"],
                "frozen_reference": reference(item),
                "answers": " || ".join(sorted(q["answers"])),
                "status": "",
                "rationale": "",
                "minutes": "",
            }
        )
    write_new(out / "review_stage_c_cases.csv", csv_text(cases))
    print(
        f"candidates 20, stage_b contexts {len(pick)} of {len(groups)} distinct, stage_c {len(cases)}"
    )


PART = 200  # Stage B contexts per packet file


def load_items(path: Path) -> dict:
    return {v["item_id"]: v for v in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


def production_stage_b(args) -> None:
    """Masked Stage B packets from contexts and frozen items only: no results file is accepted.

    The subset is the study's nested, outcome-independent rule (originals plus the first N
    rewrites per question in a fixed hash order), so N=10 < 20 < 30 only ever adds contexts.
    `--decided` (group,status) removes contexts already judged, so an expansion yields only
    the new ones. Packets show the exact wording(s) but not the representation or variant.
    """
    items = load_items(args.items)
    package = json.loads(args.contexts.read_bytes())
    reuse = published_stage_b(args.stage_b, args.published_root)[0] if args.stage_b else {}
    done = set()
    if args.decided:
        with open(args.decided, encoding="utf-8-sig", newline="") as handle:
            done = {r["group"] for r in csv.DictReader(handle) if r["status"].strip()}
    chosen = stage_b_subset(package["records"], args.stage_b_per_question)
    groups: dict[str, dict] = {}
    reused: set[str] = set()
    for r in package["records"]:
        if r["ext_id"] not in chosen:
            continue
        key = evidence_key(
            r["item_id"], r["condition"], r["included_chunk_ids"], r["context_sha256"]
        )
        if key in reuse:
            reused.add(key)
            continue
        if key in done:
            continue
        g = groups.setdefault(key, {**r, "wordings": {}})
        g["wordings"][r["ext_id"]] = (r["variant"], r["question"])
    order = sorted(groups, key=lambda k: sha256_bytes(f"{SEED}:{k}".encode()))
    out = args.out_dir
    (out / "stage_b_packets").mkdir(parents=True, exist_ok=True)
    header = [
        "# Stage B review",
        "",
        "Decide per context: delivered / not_delivered / unresolved, from the context alone.",
        "The question(s) shown are the exact wordings that retrieved this context; judge delivery",
        "of the requirement below. ⟦ ⟧ marks verbatim sentences of the item's own source passage",
        "(a pointer, not a verdict). Seeded random order; no answers, arm or representation shown.",
        "",
    ]
    parts: list[list[str]] = []
    decisions, key_rows = [], []
    for n, group in enumerate(order, 1):
        g = groups[group]
        item = items[g["item_id"]]
        shown = []
        for i, (_, text) in enumerate(blocks(g), 1):
            mark, hits = highlight(text, item, g["condition"])
            shown.append(f"#### passage {i}, {hits} highlight(s)\n\n{mark}")
        if (n - 1) % PART == 0:
            parts.append([])
        questions = sorted({q for _, q in g["wordings"].values()})
        parts[-1] += [
            f"## B{n:04d}",
            "",
            *[f"**Question:** {q}" for q in questions],
            "",
            f"**Requirement:** {reference(item)}",
            "",
            *shown,
            "",
        ]
        decisions.append({"packet_id": f"B{n:04d}", "group": group, "status": "", "note": ""})
        key_rows.append(
            {
                "packet_id": f"B{n:04d}",
                "group": group,
                "item_id": g["item_id"],
                "representation": g["condition"],
                "variants": " ".join(sorted({v for v, _ in g["wordings"].values()})),
                "ext_ids": " ".join(sorted(g["wordings"])),
            }
        )
    for i, part in enumerate(parts, 1):
        write_new(out / "stage_b_packets" / f"part_{i:02d}.md", "\n".join([*header, *part]))
    write_new(out / "stage_b_decisions_template.csv", csv_text(decisions or [{"group": ""}]))
    write_new(out / "stage_b_key_unmasked.csv", csv_text(key_rows or [{"group": ""}]))
    print(
        f"stage_b contexts to review: {len(order)} (subset {args.stage_b_per_question or 'all'} "
        f"per question; {len(reused)} reused from published judgments, {len(done)} decided earlier)"
    )


def production_stage_c(args) -> None:
    """Stage C cases (after generation): exact wording and answer pairs, no arm or representation."""
    items = load_items(args.items)
    package = json.loads(args.contexts.read_bytes())
    wording = {(r["ext_id"], r["condition"]): r for r in package["records"]}
    with open(args.rows, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    queue: dict[str, dict] = {}
    for r in rows:
        if r["stage_c_group"] and not r.get("stage_c_basis"):
            q = queue.setdefault(
                r["stage_c_group"], {"item_id": r["item_id"], "pairs": {}, "n": []}
            )
            w = wording[r["ext_id"], r["condition"]]
            q["pairs"][w["question"], r["answer"]] = w["variant"]
            q["n"].append((r["condition"], w["variant"]))
    cases, key_rows = [], []
    order = sorted(queue, key=lambda g: sha256_bytes(f"{SEED}:{g}".encode()))
    for n, group in enumerate(order, 1):
        q = queue[group]
        item = items[q["item_id"]]
        pairs = sorted(q["pairs"])
        shown = [f"Q: {a} => A: {b}" for a, b in pairs[:8]]
        if len(pairs) > 8:
            shown.append(f"(+{len(pairs) - 8} more wording/answer pairs)")
        cases.append(
            {
                "packet_id": f"C{n:04d}",
                "group": group,
                "answer_class": item["answer_class"],
                "frozen_reference": reference(item),
                "question_answer_pairs": " || ".join(shown),
                "status": "",
                "rationale": "",
            }
        )
        key_rows.append(
            {
                "packet_id": f"C{n:04d}",
                "group": group,
                "item_id": q["item_id"],
                "observations": len(q["n"]),
                "JATS": sum(c == "JATS" for c, _ in q["n"]),
                "PDF_DOCLING": sum(c == "PDF_DOCLING" for c, _ in q["n"]),
                "originals": sum(v == "original" for _, v in q["n"]),
            }
        )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_new(args.out_dir / "stage_c_review_cases.csv", csv_text(cases or [{"group": ""}]))
    write_new(args.out_dir / "stage_c_key_unmasked.csv", csv_text(key_rows or [{"group": ""}]))
    print(f"stage_c groups to adjudicate: {len(cases)}")


def extrapolate(args) -> None:
    c = args.candidates_min / args.candidate_n
    b = args.contexts_min / args.context_n
    print(f"{c:.2f} min/candidate, {b:.2f} min/context")
    for per in (10, 20, 30):
        cand = 24 * per * args.candidate_factor
        ctx = 24 * per * 2 * (1 - args.reuse)
        print(f"x{per}: {cand * c / 60:.1f} h candidates + {ctx * b / 60:.1f} h Stage B contexts")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("packets")
    p.set_defaults(function=packets)
    for flag in ("candidates", "contexts", "rows", "items", "out-dir"):
        p.add_argument(f"--{flag}", type=Path, required=True)
    p.add_argument("--stage-b", type=Path)
    p.add_argument("--published-root", type=Path)
    p = sub.add_parser("stage-b")
    p.set_defaults(function=production_stage_b)
    for flag in ("contexts", "items", "out-dir"):
        p.add_argument(f"--{flag}", type=Path, required=True)
    p.add_argument("--stage-b-per-question", type=int, choices=(10, 20, 30))
    p.add_argument("--stage-b", type=Path, help="published evaluation records to reuse")
    p.add_argument("--published-root", type=Path)
    p.add_argument("--decided", type=Path, help="CSV group,status of contexts already judged")
    p = sub.add_parser("stage-c")
    p.set_defaults(function=production_stage_c)
    for flag in ("contexts", "rows", "items", "out-dir"):
        p.add_argument(f"--{flag}", type=Path, required=True)
    p = sub.add_parser("extrapolate")
    p.set_defaults(function=extrapolate)
    for flag in ("candidates-min", "contexts-min"):
        p.add_argument(f"--{flag}", type=float, required=True)
    for flag in ("candidate-n", "context-n"):
        p.add_argument(f"--{flag}", type=int, default=20)
    p.add_argument(
        "--candidate-factor", type=float, default=1.5, help="candidates screened per accepted"
    )
    p.add_argument("--reuse", type=float, default=0.0, help="share of Stage B contexts reused")
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
