"""Evidence-loss reviewer-package supplement: full-text, masked inputs for the 73 mechanism-review cases.

Read-only on historical artifacts; writes <diagnostics>/mechanism/reviewer_supplemented/ plus a separate unmasked key.
Makes no mechanism judgment. Never reads the unmasked key directories or generated answers.
"""

import argparse
import csv
import hashlib
import io
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import locations as L
import oversized_unit_census as ix
import reformulation_study

from biorag_repro.benchmark.models import BenchmarkItem
from biorag_repro.core.storage import read_project_json
from biorag_repro.retrieval import chunking
from biorag_repro.retrieval.models import ChunkSet, ContextRecord, RankedRetrieval

SEED = 20261201
BATCHES = [13, 12, 12, 12, 12, 12]
KEY_DIR = "supplement_key_unmasked_DO_NOT_OPEN_BEFORE_DECISIONS"
TRACE_FIELDS = [
    "case_id",
    "document_id",
    "set",
    "component",
    "role",
    "component_text",
    "canonical_occurrence_matches",
    "canonical_occurrence_status",
    "indexed_chunk_matches",
    "indexed_chunk_handles",
    "indexed_chunk_ranks",
    "indexed_chunk_decisions",
    "oversized_unit_matches",
    "oversized_unit_handles",
    "oversized_unit_tokens",
]
FIELD_WORDS = {
    "segment": "primary",
    "table_cell": "table_cell",
    "native_orig": "alternate_form",
    "native_marker": "marker",
    "nontextual": "nontextual",
}

# The reviewer-rubric addendum and the masking disclosure of the first reviewer package are
# historical texts, kept privately (L.expectations("review_texts")) so that the package reproduces byte for byte.

README = """# Supplemented mechanism review package (73 cases, 6 batches)

Read `RUBRIC.md` (original text plus Addendum 1) and `MASKING_DISCLOSURE.md` first. Nothing here is a mechanism judgment.

## Per batch (`batch_NN/`)
- `cases.md`: per case the question, gold, alternative MSE sets with automated nominations, complete recorded benchmark
  evidence passages, the retrieved top-20 with ranks and assembly decisions, and the complete original assembled context.
- `chunks.md`: full text of every top-20 or nominated chunk and of every nominated oversized unit of the batch, each once.
- `decision_template.csv`: blank rows for the batch (same columns as the original template).

## On demand (`documents/`, one set per neutral document id; shared by all cases that name it)
- `<id>.index.md`: the full indexed chunk collection. Needed to look for, or rule out, other sufficient indexed routes.
- `<id>.excluded.md`: every unit excluded as oversized, complete.
- `<id>.canonical.md`: the canonical document rendered unit by unit in source order, with each unit's disposition, and every
  table's cells (position, spans, header flags), captions and footnotes.
- `<id>.source_map.csv`: every canonical source occurrence verbatim, in order, mapped to unit, status and chunks.

Handles: `k…` indexed chunk, `u…` rendered unit, `s…` source occurrence, `D-…` document. Retrieval ranks beyond 20 were not retained.
`masked_trace.csv` is the automated trace without representation or item identifiers. A text match is a nomination only.
"""


def sha(t: str) -> str:
    return hashlib.sha256(t.encode()).hexdigest()


def handle(prefix: str, value: str) -> str:
    return prefix + sha(value)[: 7 if prefix != "s" else 10]


def csv_text(rows, fields):
    b = io.StringIO()
    w = csv.DictWriter(b, fields, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return b.getvalue()


def rows_of(path: Path):
    with open(path, encoding="utf-8", newline="") as h:
        return list(csv.DictReader(h))


def fence(text: str) -> str:
    f = "`" * max([3] + [len(m) + 1 for m in re.findall(r"`{3,}", text)])
    return f"{f}text\n{text}\n{f}"


def parse_packets(md: str):
    """case id -> (question, [(rank, handle, score, tokens, decision)]) from the historical packet file."""
    out = {}
    for block in re.split(r"(?m)^## (?=E-)", md)[1:]:
        cid = block.split("\n", 1)[0].strip()
        q = re.search(r"(?m)^\*\*Question:\*\* (.*)$", block).group(1)
        top = re.findall(r"(?m)^\| (\d+) \| `(k\w+)` \| (\S+) \| (\d+) \| (\w+) \|", block)
        out[cid] = (q, top)
    return out


def build(a) -> None:
    mech, out = a.mechanism, a.mechanism / "reviewer_supplemented"
    if out.exists() or (mech / KEY_DIR).exists():
        sys.exit("supplement output already exists")
    old = mech / "reviewer"
    recorded = {
        ln.split("  ", 1)[1].removeprefix("./"): ln.split("  ", 1)[0]
        for ln in (mech.parent / "SHA256SUMS").read_text().splitlines()
    }
    old_files = {
        f"mechanism/reviewer/{p.name}": hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(old.iterdir())
    }
    if any(recorded.get(k) != v for k, v in old_files.items()):
        sys.exit(f"historical reviewer files differ from {L.DIAGNOSTICS}/SHA256SUMS")
    packets = parse_packets((old / "mechanism_packets.md").read_text(encoding="utf-8"))
    template = rows_of(old / "mechanism_decision_template.csv")
    fields = list(template[0])
    order = [r["case_id"] for r in template]
    if not (order == list(packets) and len(order) == len(set(order)) == 73 == sum(BATCHES)):
        sys.exit("historical case ids/order are not as expected")
    trace = rows_of(old / "mechanism_trace.csv")

    env = ix.Env(a)
    table = rows_of(a.table)
    fail = {}
    for r in table:
        if r["repeat_index"] == "1" and r["evidence_delivered"] == "no":
            fail["E-" + sha(f"mech|{r['item_id']}|{r['condition']}")[:8]] = r
    if set(fail) != set(order):
        sys.exit("case ids do not match the confirmed failures")
    items = {
        json.loads(x)["item_id"]: BenchmarkItem.model_validate_json(x)
        for x in a.items.read_text(encoding="utf-8").splitlines()
    }
    ctx_rec = {
        (r["item_id"], r["condition"]): r
        for r in env.pkg["records"]
        if r["matrix_arm"] == "confirmatory"
    }

    colls, sets = {}, {}
    for rep in ix.REPS:
        _, idx = env.index(rep)
        with chunking.verified_once():
            colls[rep] = reformulation_study.Collection(env.root, env.pkg, rep)
        for ref in idx.chunk_sets:
            cs = read_project_json(env.root / ref.logical_ref, ref.sha256, ChunkSet)
            sets[rep, cs.input.paper_id] = cs

    check = Counter()
    handles = {}  # handle -> full id, collision-checked

    def h(prefix, value):
        k = handle(prefix, value)
        if handles.setdefault(k, value) != value:
            sys.exit(f"handle collision {k}")
        return k

    # ---------------------------------------------------------------- documents
    docs, files, key_docs = {}, {}, []
    pairs = sorted(
        {(fail[c]["condition"], fail[c]["paper_id"]) for c in order},
        key=lambda p: sha(f"{SEED}:doc-order:{p}"),
    )
    for rep, paper in pairs:
        cs = sets[rep, paper]
        did = "D-" + sha(f"mech-doc|{SEED}|{paper}|{rep}")[:6]
        if did in {d["id"] for d in docs.values()}:
            sys.exit("document id collision")
        coll = colls[rep]
        chunk_ids = list(cs.chunk_ids)
        check["chunk_set_equals_index_collection"] += set(chunk_ids) == {
            c for c, ch in coll.by_id.items() if ch.input.paper_id == paper
        }
        doc = env.canonical(cs.input.canonical)
        occ = chunking.discover_occurrences(doc, cs.input.canonical)
        check["occurrences_reconstructed_equal_record"] += occ == cs.occurrences
        settings = ix.load_configuration(cs.configuration, env.root)
        units = chunking.render_units(doc, occ, settings.chunking_algorithm)
        diag = {d.unit_id: d for d in cs.diagnostics}
        over = {k: d for k, d in diag.items() if d.code == "oversized"}
        check["oversized_text_equals_reconstructed_unit"] += all(
            any(u.unit_id == k and u.context + u.text == d.rendered_text for u in units)
            for k, d in over.items()
        )
        acc = {x.occurrence_id: x for x in cs.accounting}

        index_md = [
            f"# {did}: full indexed chunk collection ({len(chunk_ids)} chunks, source order)",
            "",
        ]
        for c in chunk_ids:
            ch = coll.by_id[c]
            index_md += [
                f"## {h('k', c)} ({ch.construction_tokens} BGE tokens)",
                "",
                fence(ch.rendered_text),
                "",
            ]
        excl_md = [
            f"# {did}: units excluded as oversized (> 384 BGE tokens), complete ({len(over)})",
            "",
        ]
        for k, d in over.items():
            excl_md += [
                f"## {h('u', k)} {d.kind} ({d.actual_tokens} BGE tokens)",
                "",
                fence(d.rendered_text),
                "",
            ]

        canon_md = [
            f"# {did}: canonical document, rendered units in source order",
            "",
            "Verbatim source occurrences are in the matching source_map.csv.",
            "",
        ]
        occ_unit = defaultdict(list)
        for u in units:
            uh = h("u", u.unit_id)
            content = [
                x.occurrence_id
                for x in u.contributors
                if x.usage in ("content", "content_continuation")
            ]
            for o in content:
                occ_unit[o].append(uh)
            chunks_of = list(dict.fromkeys(h("k", c) for o in content for c in acc[o].chunk_ids))
            if u.unit_id in over:
                state = "EXCLUDED as oversized"
            elif u.unsupported_reason is not None:
                state = f"not indexed (unsupported: {u.unsupported_reason})"
            else:
                state = "indexed in " + (" ".join(chunks_of) or "(no content occurrence)")
            canon_md += [f"## {uh} {u.kind}: {state}", "", fence(u.context + u.text), ""]
            if u.uncertainty:
                canon_md += ["Recorded uncertainty: " + "; ".join(u.uncertainty), ""]
        nodes = {n.node_id: n for n in doc.nodes}
        kids = defaultdict(list)
        for n in doc.nodes:
            kids[n.parent_node_id].append(n.node_id)
        by_owner = defaultdict(list)
        for o in occ:
            by_owner[o.owner_node_id].append(o)

        def subtree(nid):
            ids, todo = {nid}, [nid]
            while todo:
                for c in kids[todo.pop()]:  # noqa: B023
                    ids.add(c)
                    todo.append(c)
            return [o for o in occ if o.owner_node_id in ids and o.text is not None]  # noqa: B023

        def note(nid):
            return (
                " ".join(
                    f"[{h('s', o.occurrence_id)}] {o.text}" for o in subtree(nid) if o.text.strip()
                )
                or "(no text)"
            )

        tables = [n for n in doc.nodes if n.table is not None]
        canon_md += [f"# Table structure ({len(tables)} table(s))", ""]
        for i, n in enumerate(tables, 1):
            t = n.table
            canon_md += [
                f"## Table {i}: {t.row_count} rows x {t.column_count} columns, structure {t.structure_state}",
                "",
            ]
            for label, ids, rel in (
                ("Caption", t.caption_node_ids, t.caption_relation_state),
                ("Footnote", t.footnote_node_ids, t.footnote_relation_state),
            ):
                canon_md.append(f"{label} relation: {rel}")
                canon_md += [fence(note(x)) for x in ids]
            lines = [
                f"r{c.row} c{c.column} span {c.row_span}x{c.column_span} header={c.is_header}"
                + (
                    f" column_header={c.native_column_header} row_header={c.native_row_header} row_section={c.native_row_section}"
                    if c.native_column_header is not None
                    else ""
                )
                + f" | {c.text}"
                for c in t.cells
            ]
            canon_md += [fence("\n".join(lines)), ""]
            check["table_cells_written"] += len(lines)
            check["table_cells_recorded"] += len(t.cells)

        smap = []
        for pos, o in enumerate(occ, 1):
            x = acc[o.occurrence_id]
            smap.append(
                {
                    "order": pos,
                    "source_handle": h("s", o.occurrence_id),
                    "node_kind": nodes[o.owner_node_id].kind,
                    "field": FIELD_WORDS[o.field],
                    "content_state": o.content_state,
                    "status": x.status,
                    "exclusion_reason": x.reason or "",
                    "unit_handles": " ".join(dict.fromkeys(occ_unit[o.occurrence_id])),
                    "chunk_handles": " ".join(h("k", c) for c in x.chunk_ids),
                    "text": "" if o.text is None else o.text,
                }
            )
        paths = {
            "index": f"documents/{did}.index.md",
            "excluded": f"documents/{did}.excluded.md",
            "canonical": f"documents/{did}.canonical.md",
            "source_map": f"documents/{did}.source_map.csv",
        }
        files[paths["index"]] = "\n".join(index_md)
        files[paths["excluded"]] = "\n".join(excl_md)
        files[paths["canonical"]] = "\n".join(canon_md)
        files[paths["source_map"]] = csv_text(smap, list(smap[0]))
        check["index_chunks_verbatim"] += all(
            fence(coll.by_id[c].rendered_text) in files[paths["index"]] for c in chunk_ids
        )
        check["excluded_units_verbatim"] += all(
            fence(d.rendered_text) in files[paths["excluded"]] for d in over.values()
        )
        back = list(csv.DictReader(io.StringIO(files[paths["source_map"]], newline="")))
        check["source_map_text_round_trips"] += [r["text"] for r in back] == [
            o.text or "" for o in occ
        ]
        docs[rep, paper] = {"id": did, "cs": cs, "over": over, "chunks": chunk_ids, "paths": paths}
        key_docs.append({"document_id": did, "paper_id": paper, "representation": rep})

    # ---------------------------------------------------------------- cases and batches
    trace_by_case = defaultdict(list)
    for r in trace:
        trace_by_case[r["case_id"]].append(r)
    masked, key_cases, batch_info = [], [], []
    start = 0
    for bno, size in enumerate(BATCHES, 1):
        ids = order[start : start + size]
        start += size
        bname = f"batch_{bno:02d}"
        md = [f"# Batch {bno:02d}: cases {start - size + 1}-{start} of 73 (original order)", ""]
        need_chunks, need_units, used_docs = {}, {}, []
        for cid in ids:
            r = fail[cid]
            rep, paper, item = r["condition"], r["paper_id"], items[r["item_id"]]
            d = docs[rep, paper]
            used_docs.append(d["id"])
            rec = ctx_rec[r["item_id"], rep]
            cr = read_project_json(
                env.root / rec["context_record"]["logical_ref"],
                rec["context_record"]["sha256"],
                ContextRecord,
            )
            ranked = read_project_json(
                env.root / cr.retrieval.logical_ref, cr.retrieval.sha256, RankedRetrieval
            )
            coll = colls[rep]
            dec = {x.chunk_id: x for x in cr.decisions}
            top = [
                (
                    str(x.rank),
                    h("k", x.chunk.artifact_id),
                    str(round(x.score, 3)),
                    str(coll.by_id[x.chunk.artifact_id].construction_tokens),
                    dec[x.chunk.artifact_id].decision,
                )
                for x in ranked.hits
            ]
            old_q, old_top = packets[cid]
            check["top20_equals_historical_packet"] += top == old_top
            check["question_equals_historical_packet"] += old_q == item.question
            check["context_equals_frozen_package"] += (
                cr.exact_context == rec["context"]
                and sha(cr.exact_context) == rec["context_sha256"]
            )
            check["context_is_included_chunks_in_order"] += cr.exact_context == "\n\n".join(
                "[evidence]\n" + coll.by_id[c].rendered_text + "\n[/evidence]"
                for c in cr.included_chunk_ids
            )
            for x in ranked.hits:
                need_chunks[x.chunk.artifact_id] = (d["id"], coll.by_id[x.chunk.artifact_id])
            nominated_k, nominated_u = [], []
            for t in trace_by_case[cid]:
                if (t["item_id"], t["representation"]) != (r["item_id"], rep):
                    sys.exit("historical trace row disagrees with the official table")
                ks, us = t["indexed_chunk_ids"].split(), t["oversized_unit_ids"].split()
                for c in ks:
                    need_chunks[c] = (d["id"], coll.by_id[c])
                for u in us:
                    need_units[u] = (d["id"], d["over"][u])
                nominated_k += ks
                nominated_u += us
                m = {k: t[k] for k in TRACE_FIELDS if k in t}
                m |= {
                    "document_id": d["id"],
                    "indexed_chunk_handles": " ".join(h("k", c) for c in ks),
                    "oversized_unit_handles": " ".join(h("u", u) for u in us),
                }
                masked.append(m)
            gold = {
                k: v
                for k, v in item.gold.model_dump(mode="json").items()
                if v not in (None, [], "")
            }
            md += [
                f"## {cid}",
                "",
                f"Document: `{d['id']}` ({len(d['chunks'])} indexed chunks, {len(d['over'])} oversized-excluded units)",
                "",
                f"**Question:** {item.question}",
                "",
                "**Gold:**",
                "",
                fence(json.dumps(gold, ensure_ascii=False)),
                "",
                "### Alternative MSE sets and automated nominations (not judgments)",
                "",
            ]
            for t in trace_by_case[cid]:
                if t["set"] == "ref":
                    continue
                ks = t["indexed_chunk_ids"].split()
                where = [
                    f"{h('k', c)} (rank {dec[c].rank}, {dec[c].decision})"
                    if c in dec
                    else f"{h('k', c)} (outside top-20)"
                    for c in ks
                ]
                where += [
                    f"{h('u', u)} (excluded oversized)" for u in t["oversized_unit_ids"].split()
                ]
                md.append(
                    f"- **S{t['set']}.C{t['component']}** [{t['role']}] “{t['component_text']}” — canonical text matches: {t['canonical_occurrence_matches']}; nominated: {', '.join(where) or 'none by automated match (not evidence of absence)'}"
                )
            refs = item.jats_refs if rep == "JATS" else item.pdf_refs
            ref_rows = [t for t in trace_by_case[cid] if t["set"] == "ref"]
            check["recorded_passage_count_equals_trace"] += len(refs) == len(ref_rows)
            md += ["", "### Recorded benchmark evidence passages (complete)", ""]
            for k, (rf, t) in enumerate(zip(refs, ref_rows, strict=True), 1):
                lab = ", ".join(
                    f"{n}={v!r}"
                    for n, v in (
                        ("section", rf.section),
                        ("table", rf.table_id),
                        ("row", rf.row_label),
                        ("column", rf.column_label),
                    )
                    if v
                )
                where = [
                    f"{h('k', c)} (rank {dec[c].rank}, {dec[c].decision})"
                    if c in dec
                    else f"{h('k', c)} (outside top-20)"
                    for c in t["indexed_chunk_ids"].split()
                ]
                where += [
                    f"{h('u', u)} (excluded oversized)" for u in t["oversized_unit_ids"].split()
                ]
                md += [
                    f"**R{k}** ({lab or 'no label'}); nominated: {', '.join(where) or 'none by automated match (not evidence of absence)'}",
                    "",
                    fence(rf.source_text),
                    "",
                ]
                check["recorded_passages_verbatim"] += 1
            md += [
                "### Retrieved top-20 and original assembly decisions (full chunk text in chunks.md)",
                "",
                f"Stop reason `{cr.stop_reason}`; context {cr.generator_tokens} Qwen tokens; {len(cr.included_chunk_ids)} chunks included.",
                "",
                "| rank | chunk | score | BGE tok | assembly | duplicate of rank |",
                "|---:|---|---:|---:|---|---:|",
            ]
            for x, row in zip(ranked.hits, top, strict=True):
                md.append(
                    f"| {row[0]} | `{row[1]}` | {row[2]} | {row[3]} | {row[4]} | {dec[x.chunk.artifact_id].duplicate_of_rank or ''} |"
                )
            md += [
                "",
                "### Complete original assembled context (exact)",
                "",
                fence(cr.exact_context),
                "",
            ]
            key_cases.append(
                {
                    "case_id": cid,
                    "document_id": d["id"],
                    "item_id": r["item_id"],
                    "context_record": rec["context_record"]["logical_ref"],
                }
            )
            if fence(cr.exact_context) in "\n".join(md):
                check["context_verbatim_in_cases_file"] += 1
        cm = [
            f"# Batch {bno:02d}: full text of top-20 and nominated chunks, and nominated oversized units (each once)",
            "",
        ]
        for did in sorted(set(used_docs)):
            cm += [f"## Document {did}", ""]
            for c, (dd, ch) in sorted(need_chunks.items(), key=lambda kv: h("k", kv[0])):
                if dd == did:
                    cm += [
                        f"### {h('k', c)} ({ch.construction_tokens} BGE tokens)",
                        "",
                        fence(ch.rendered_text),
                        "",
                    ]
            for u, (dd, dg) in need_units.items():
                if dd == did:
                    cm += [
                        f"### {h('u', u)} EXCLUDED oversized {dg.kind} ({dg.actual_tokens} BGE tokens)",
                        "",
                        fence(dg.rendered_text),
                        "",
                    ]
        files[f"{bname}/cases.md"] = "\n".join(md)
        files[f"{bname}/chunks.md"] = "\n".join(cm)
        files[f"{bname}/decision_template.csv"] = csv_text(
            [t for t in template if t["case_id"] in ids], fields
        )
        text = files[f"{bname}/chunks.md"]
        check["batch_chunks_verbatim_once"] += all(
            text.count(f"### {h('k', c)} (") == 1 and fence(ch.rendered_text) in text
            for c, (_, ch) in need_chunks.items()
        )
        check["batch_units_verbatim_once"] += all(
            text.count(f"### {h('u', u)} EXCLUDED") == 1 and fence(dg.rendered_text) in text
            for u, (_, dg) in need_units.items()
        )
        batch_info.append({"batch": bname, "case_ids": ids, "documents": sorted(set(used_docs))})

    original_rubric = (old / "RUBRIC.md").read_text(encoding="utf-8")
    files["RUBRIC.md"] = original_rubric + L.expectations("review_texts")["addendum"]
    files["README.md"] = README
    files["MASKING_DISCLOSURE.md"] = L.expectations("review_texts")["disclosure"].format(
        cases=", ".join(order[:3]), key=KEY_DIR
    )
    files["decision_template.csv"] = (old / "mechanism_decision_template.csv").read_text(
        encoding="utf-8"
    )
    files["masked_trace.csv"] = csv_text(masked, TRACE_FIELDS)

    # ---------------------------------------------------------------- validation
    n_docs, n_cases = len(docs), len(order)
    shared = [t for t in TRACE_FIELDS if t in trace[0]]
    by_old = [[r[k] for k in shared] for cid in order for r in trace_by_case[cid]]
    banned = set(items) | {r["item_id"] for r in table}
    all_text = "\n".join(files.values())
    expect = {
        k: n_docs
        for k in (
            "chunk_set_equals_index_collection",
            "occurrences_reconstructed_equal_record",
            "oversized_text_equals_reconstructed_unit",
            "index_chunks_verbatim",
            "excluded_units_verbatim",
            "source_map_text_round_trips",
        )
    }
    expect |= {
        k: n_cases
        for k in (
            "top20_equals_historical_packet",
            "question_equals_historical_packet",
            "context_equals_frozen_package",
            "context_is_included_chunks_in_order",
            "context_verbatim_in_cases_file",
            "recorded_passage_count_equals_trace",
        )
    }
    expect |= {k: len(BATCHES) for k in ("batch_chunks_verbatim_once", "batch_units_verbatim_once")}
    results = {
        k: {"observed": check[k], "expected": v, "pass": check[k] == v} for k, v in expect.items()
    }
    flat = {
        "case_ids_and_order_preserved": [c for b in batch_info for c in b["case_ids"]] == order,
        "batch_sizes_10_to_15": all(10 <= len(b["case_ids"]) <= 15 for b in batch_info),
        "masked_trace_rows_equal_historical": len(masked) == len(trace)
        and [[r[k] for k in shared] for r in masked] == by_old,
        "masked_trace_has_no_identifier_columns": not {"item_id", "representation", "paper_id"}
        & set(TRACE_FIELDS),
        "all_table_cells_written": check["table_cells_written"] == check["table_cells_recorded"],
        "rubric_original_is_unchanged_prefix": files["RUBRIC.md"].startswith(original_rubric),
        "decision_templates_blank": all(
            not v for r in template for k, v in r.items() if k != "case_id"
        ),
        "no_benchmark_item_ids_in_package": not any(i in all_text for i in banned),
        "historical_reviewer_files_unchanged": all(
            hashlib.sha256((mech.parent / k).read_bytes()).hexdigest() == v
            for k, v in old_files.items()
        ),
    }
    labels = {
        name: [w for w in ("JATS", "PDF_DOCLING") if w in text] for name, text in files.items()
    }
    labels = {k: v for k, v in labels.items() if v}
    ok = all(r["pass"] for r in results.values()) and all(flat.values())
    validation = {
        "all_pass": ok,
        "per_document_case_batch_checks": results,
        "checks": flat,
        "counts": {
            "cases": n_cases,
            "documents": n_docs,
            "trace_rows": len(masked),
            "table_cells": check["table_cells_written"],
            "recorded_passages": check["recorded_passages_verbatim"],
        },
    }
    if not ok:
        sys.exit(json.dumps(validation, indent=1))
    files["validation.json"] = json.dumps(validation, indent=1)
    files["manifest.json"] = json.dumps(
        {"batches": batch_info, "documents": {d["id"]: d["paths"] for d in docs.values()}}, indent=1
    )
    for name, text in files.items():
        reformulation_study.write_new(out / name, text)
    reformulation_study.write_new(
        out / "SHA256SUMS",
        "".join(
            f"{hashlib.sha256((out / n).read_bytes()).hexdigest()}  {n}\n" for n in sorted(files)
        ),
    )
    key = mech / KEY_DIR
    reformulation_study.write_new(
        key / "format_name_literals_in_source_text.json", json.dumps(labels, indent=1)
    )
    reformulation_study.write_new(key / "document_key.csv", csv_text(key_docs, list(key_docs[0])))
    reformulation_study.write_new(key / "case_key.csv", csv_text(key_cases, list(key_cases[0])))
    reformulation_study.write_new(
        key / "handle_key.csv",
        csv_text(
            [{"handle": k, "full_id": v} for k, v in sorted(handles.items())], ["handle", "full_id"]
        ),
    )
    print(
        json.dumps(
            {
                "all_pass": ok,
                "counts": validation["counts"],
                "files_with_format_name_literals": len(labels),
            },
            indent=1,
        )
    )


def main(argv=None):
    data = L.EXTENSION_DATA
    rd = L.ORIGINAL_DATA / "evaluation/final_test"
    rp = L.ORIGINAL_REPOSITORY
    p = argparse.ArgumentParser()
    p.add_argument("--published", type=Path, default=rd / "stage_b_inputs_seed731902/published")
    p.add_argument("--canonical-root", type=Path, default=rp / "artifacts/phase8")
    p.add_argument(
        "--extra-canonical-roots",
        type=Path,
        nargs="*",
        default=[
            L.PILOT_ROOT,
            L.PILOT_ROOT / "dev35",
            rp / "artifacts/phase4_pass_c/p027_pair",
            rp / "artifacts/phase4_publication_authorization_stage1/p027_reproduction",
        ],
    )
    p.add_argument(
        "--bge-root",
        type=Path,
        default=rp / "models/bge-base-en-v1.5/a5beb1e3e68b9ab74eb54cfd186867f64f240e1a",
    )
    p.add_argument(
        "--qwen-root",
        type=Path,
        default=rp / "models/qwen3-8b-tokenizer/b968826d9c46dd6066d109eabc6255188de91218",
    )
    p.add_argument(
        "--table",
        type=Path,
        default=rd
        / "stage_a_published_seed20261124/analysis/analysis_table/drv_9b50643706ddbab70c4fe5c274a1ef83c5a95784d44d2730ef2365abe6945ff1.csv",
    )
    p.add_argument(
        "--items",
        type=Path,
        default=L.ORIGINAL_DATA / "benchmark/releases/benchmark_v1/items.jsonl",
    )
    p.add_argument("--mechanism", type=Path, default=data / f"{L.DIAGNOSTICS}/mechanism")
    build(p.parse_args(argv))


if __name__ == "__main__":
    main()
