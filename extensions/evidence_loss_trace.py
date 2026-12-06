"""Evidence-loss trace: prepare the mechanistic evidence-failure investigation for researcher review.

Builds, for the 73 confirmed evidence-delivery failures of the original confirmatory campaign
(repeat 1; 52 JATS, 21 PDF_DOCLING; the 26 unresolved Stage B judgments are kept apart):
  * a diagnostic rubric (written BEFORE any aggregate finding is produced),
  * an AUTOMATED STRUCTURAL TRACE per case (canonical occurrence -> indexed chunks / oversized unit ->
    top-20 retrieval rank -> assembly decision). Text matching only nominates candidate passages;
    it never establishes scientific sufficiency,
  * compact masked reviewer packets and a blank decision template,
  * an unmasked key kept in a separate directory.
No mechanism is judged here. Writes new files only under <diagnostics>/mechanism/.
"""

import argparse
import csv
import hashlib
import io
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import locations as L
import oversized_unit_census as ix
import reformulation_study

from biorag_repro.benchmark.models import BenchmarkItem
from biorag_repro.core.storage import read_project_json
from biorag_repro.retrieval import chunking
from biorag_repro.retrieval.models import ChunkSet, ContextRecord, RankedRetrieval

REPS = reformulation_study.REPRESENTATIONS
SEED = 20261201
WINDOW = 260


def sha(t: str) -> str:
    return hashlib.sha256(t.encode()).hexdigest()


def norm(s: str) -> str:
    s = re.sub(
        "\u00ad\\s*", "", unicodedata.normalize("NFKC", s)
    )  # soft hyphen and a following space (PDF hyphenation)
    s = re.sub(r"(\w)- (\w)", r"\1\2", s)  # hyphenation artifacts such as 'inclu- sion'
    s = s.replace("−", "-").replace("–", "-").replace("—", "-")
    return re.sub(r"\s+", " ", s).casefold().strip()


def csv_text(rows, fields=None):
    fields = fields or list(rows[0])
    b = io.StringIO()
    w = csv.DictWriter(b, fields, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return b.getvalue()


RUBRIC = """# Evidence-delivery failure diagnostic rubric (written before any aggregate mechanism finding)

Scope: the 73 confirmed `not_delivered` Stage B judgments at repeat 1 of the original confirmatory experiment.
The 26 unresolved Stage B judgments are NOT in this review. Each case is one (benchmark item, representation) context.
The reviewer is shown the question, the gold answer, every alternative minimum sufficient evidence (MSE) set with its
required components, an AUTOMATED trace of where candidate passages sit, and short exact excerpts.

## What the automated trace is, and is not
The trace nominates *candidate* passages by normalized substring match of each required component's text
(case-folded; soft hyphens, hyphenation artifacts and Unicode dashes normalized). It can miss a valid passage (paraphrase,
table layout, numerals in another notation) and it can nominate a passage that does not satisfy the requirement
(the same words in a different context). **Nothing in the trace is a sufficiency judgment.** "No automated match" is not
evidence that the paper lacks the fact. Answer strings are never used as evidence.

## Judgments requested per case (all by the researcher)
1. For EACH alternative MSE set: is every required component supported by an exact passage in the canonical source text, and
   where is each such passage (canonical only / oversized-excluded unit / which indexed chunk)?
   Record in `set_route_summary` (free text, one clause per set) and use the status words below.
2. Mechanism flags (several may be `yes`; none is exclusive). Use `yes`, `no`, or `uncertain`.
   - `F1_canonical_not_indexed`: required evidence is preserved canonically but no indexed chunk carries it (for any reason).
   - `F2_oversized_exclusion_affects_required_evidence`: a unit holding required evidence was excluded whole for exceeding 384 BGE tokens.
        Also fill `F2_scope`: `all_routes_lost` (every valid MSE set loses a required component to exclusion) /
        `some_route_lost_other_route_indexed` (a relevant passage was excluded, but at least one complete valid set remains indexed) / `not_applicable`.
        Excluding a relevant passage is not the same as losing every sufficient route; say which.
   - `F3_indexed_not_retrieved`: a required component (or a complete set) is in indexed chunks but those chunks are not among the 20 retrieved candidates.
   - `F4_retrieved_excluded_at_assembly`: a chunk carrying required evidence was retrieved but not included (`nonfitting`, `not_processed`, or `duplicate` of a non-sufficient copy).
   - `F5_incomplete_or_distributed_mse`: the required components are spread over several chunks/places and the context carries only some of them.
   - `F6_unfaithful_evidence`: required text is present in the context but altered/flattened/mis-rendered so that it no longer supports the requirement.
   - `F7_other_interacting`: another mechanism, or an interaction not captured above (describe).
   - `F8_unresolved_insufficient_diagnostic_evidence`: the packet does not allow a scientific judgment (say what is missing).
3. `earliest_verified_failure_stage` (single value, optional; do not force when mechanisms interact):
   `canonical | index | retrieval | assembly | rendering_faithfulness | not_determined`.
4. `sufficient_indexed_evidence_ruled_out`: `yes | no | cannot_rule_out`. If a sufficient indexed route cannot be ruled out,
   say `cannot_rule_out` and do NOT record F1/F2 as the explanation.
5. `confidence` (`high|medium|low`), `notes` (cite chunk handles, ranks, component numbers).

## Status words for an MSE set route
`complete_in_context` (should not occur for these cases; flag as inconsistency), `complete_indexed_not_in_context`,
`partial_indexed`, `component_in_excluded_unit`, `component_absent_from_index_and_exclusions_unverified`, `unfaithful_in_context`.

## Masking and its limits
Representation, arm, answers, correctness and Stage B rationale are withheld; chunk ids are shortened; cases are in seeded random order.
Masking is NOT complete: source-format traces (table serialization, hyphenation artifacts, section tags, chunk granularity)
can reveal the representation. Same-question cases can be recognized by identical wording. The unmasked mapping is a separate file
and must not be opened before decisions are saved.

## Limits on exhaustive evidence discovery
- Matching is substring-based on the retained canonical/index text; paraphrase, equations, figures and table cells split across
  occurrences can escape it. Retrieval ranks beyond 20 are not retained. Per-component discovery is therefore a nomination aid, and
  the reviewer's reading of the canonical passages shown (and the paper where needed) decides.
"""

README = """# Mechanism review packets (73 confirmed evidence-delivery failures)

Read `RUBRIC.md` first. Review `mechanism_packets.md` (one packet per case), fill `mechanism_decision_template.csv`
(one row per case; blank columns are yours), and only then open `../mechanism_key_unmasked_DO_NOT_OPEN_BEFORE_DECISIONS/`.
`mechanism_trace.csv` has the full machine-readable trace (full chunk ids, ranks, decisions, match locations) for audit.
Nothing in these files is a scientific judgment of a mechanism.
"""

DECISION_FIELDS = [
    "case_id",
    "set_route_summary",
    "F1_canonical_not_indexed",
    "F2_oversized_exclusion_affects_required_evidence",
    "F2_scope",
    "F3_indexed_not_retrieved",
    "F4_retrieved_excluded_at_assembly",
    "F5_incomplete_or_distributed_mse",
    "F6_unfaithful_evidence",
    "F7_other_interacting",
    "F8_unresolved_insufficient_diagnostic_evidence",
    "earliest_verified_failure_stage",
    "sufficient_indexed_evidence_ruled_out",
    "confidence",
    "notes",
    "reviewer",
    "decided_utc",
]


def window(text: str, needle_norm: str, width=WINDOW) -> str | None:
    """Exact original-text excerpt around the first normalized match (best effort alignment on a normalized copy)."""
    # build normalized text with a map back to original offsets
    out, mp, prev_space, after_shy = [], [], False, False
    for i, ch in enumerate(text):
        n = unicodedata.normalize("NFKC", ch)
        if ch == "\u00ad":
            after_shy = True
            continue
        if after_shy and ch.isspace():
            continue
        after_shy = False
        n = n.replace("−", "-").replace("–", "-").replace("—", "-").casefold()
        for c in n:
            if c.isspace():
                if prev_space or not out:
                    continue
                c, prev_space = " ", True
            else:
                prev_space = False
            out.append(c)
            mp.append(i)
    joined = "".join(out)
    j = joined.find(needle_norm)
    if j < 0:
        return None
    a, b = mp[j], mp[min(j + len(needle_norm) - 1, len(mp) - 1)]
    s, e = max(0, a - width), min(len(text), b + 1 + width)
    return ("…" if s else "") + text[s:e] + ("…" if e < len(text) else "")


def build(args) -> None:
    out = args.out
    env = ix.Env(args)
    with open(args.table, encoding="utf-8") as handle:
        table = list(csv.DictReader(handle))
    fail = [r for r in table if r["repeat_index"] == "1" and r["evidence_delivered"] == "no"]
    unresolved = [
        r for r in table if r["repeat_index"] == "1" and r["evidence_delivered"] == "non_evaluable"
    ]
    ver = {
        "confirmed_failures": len(fail),
        "JATS": sum(r["condition"] == "JATS" for r in fail),
        "PDF_DOCLING": sum(r["condition"] == "PDF_DOCLING" for r in fail),
        "distinct_items": len({r["item_id"] for r in fail}),
        "unresolved_stage_b_kept_separate": len(unresolved),
        "unresolved_by_representation": dict(Counter(r["condition"] for r in unresolved)),
        "stage_b_status_all_not_delivered": all(
            r["stage_b_status"] == "not_delivered" for r in fail
        ),
        "context_composition": dict(Counter(r["context_composition"] for r in fail)),
    }
    sbj = {}
    for f in (args.root_pub / "evaluation/stage_b/stage_b_judgment").glob("drv_*.json"):
        j = json.loads(f.read_bytes())
        sbj[j["item_id"], j["representation"]] = j
    ver["stage_b_record_reason"] = dict(
        Counter(sbj[r["item_id"], r["condition"]]["reason"] for r in fail)
    )
    ver["stage_b_record_basis"] = dict(
        Counter(sbj[r["item_id"], r["condition"]]["basis"] for r in fail)
    )
    if not (
        ver["confirmed_failures"] == 73
        and ver["JATS"] == 52
        and ver["PDF_DOCLING"] == 21
        and ver["unresolved_stage_b_kept_separate"] == 26
        and ver["stage_b_status_all_not_delivered"]
    ):
        sys.exit(
            f"official counts differ from the expected 73 (52 JATS / 21 PDF) and 26 unresolved: {ver}"
        )
    items = {
        json.loads(x)["item_id"]: BenchmarkItem.model_validate_json(x)
        for x in args.items.read_text(encoding="utf-8").splitlines()
    }
    ctx_rec = {
        (r["item_id"], r["condition"]): r
        for r in env.pkg["records"]
        if r["matrix_arm"] == "confirmatory"
    }

    cases, trace_rows, key_rows, tmpl = [], [], [], []
    handle_map = {}
    colls = {}
    chunk_sets = {}
    for rep in REPS:
        e, idx = env.index(rep)
        with chunking.verified_once():
            colls[rep] = reformulation_study.Collection(env.root, env.pkg, rep)
        for ref in idx.chunk_sets:
            cs = read_project_json(env.root / ref.logical_ref, ref.sha256, ChunkSet)
            chunk_sets[rep, cs.input.paper_id] = cs
    check = Counter()
    for r in sorted(fail, key=lambda r: sha(f"{SEED}:mech-order:{r['item_id']}|{r['condition']}")):
        item_id, rep, paper = r["item_id"], r["condition"], r["paper_id"]
        item = items[item_id]
        cid = "E-" + sha(f"mech|{item_id}|{rep}")[:8]
        cs = chunk_sets[rep, paper]
        coll = colls[rep]
        rec = ctx_rec[item_id, rep]
        cr = read_project_json(
            env.root / rec["context_record"]["logical_ref"],
            rec["context_record"]["sha256"],
            ContextRecord,
        )
        check["context_record_matches_stage_b_judgment"] += cr.retrieval.artifact_id == sbj[
            item_id, rep
        ]["retrieval"]["artifact_id"] and record_context_ok(cr, sbj[item_id, rep])
        ranked = read_project_json(
            env.root / cr.retrieval.logical_ref, cr.retrieval.sha256, RankedRetrieval
        )
        rank_of = {h.chunk.artifact_id: h.rank for h in ranked.hits}
        decision_of = {d.chunk_id: d.decision for d in cr.decisions}
        paper_chunks = [(cid_, ch) for cid_, ch in coll.by_id.items() if ch.input.paper_id == paper]
        acc_by_id = {a.occurrence_id: a for a in cs.accounting}
        oversize = [d for d in cs.diagnostics if d.code == "oversized"]
        # ---- evidence requirements and candidate nomination
        set_rows, comp_trace = [], []
        for si, es in enumerate(item.evidence_sets):
            comps = []
            for ci, comp in enumerate(es.components):
                n = norm(comp.text)
                found_chunks = [
                    (cid_, ch) for cid_, ch in paper_chunks if n and n in norm(ch.rendered_text)
                ]
                found_over = [
                    d for d in oversize if n and d.rendered_text and n in norm(d.rendered_text)
                ]
                found_occ = [o for o in cs.occurrences if o.text and n and n in norm(o.text)]
                occ_status = Counter(acc_by_id[o.occurrence_id].status for o in found_occ)
                entry = {
                    "set": si + 1,
                    "component": ci + 1,
                    "role": comp.role,
                    "text": comp.text,
                    "indexed_chunk_matches": [
                        {
                            "chunk_id": c_,
                            "rank": rank_of.get(c_),
                            "decision": decision_of.get(c_),
                            "tokens_bge": ch.construction_tokens,
                            "excerpt": window(ch.rendered_text, n),
                        }
                        for c_, ch in found_chunks
                    ],
                    "oversized_unit_matches": [
                        {
                            "unit_id": d.unit_id,
                            "kind": d.kind,
                            "tokens_bge": d.actual_tokens,
                            "excerpt": window(d.rendered_text, n, 320),
                        }
                        for d in found_over
                    ],
                    "canonical_occurrence_matches": len(found_occ),
                    "canonical_occurrence_status": dict(occ_status),
                }
                comps.append(entry)
                comp_trace.append(entry)
                trace_rows.append(
                    {
                        "case_id": cid,
                        "item_id": item_id,
                        "representation": rep,
                        "set": si + 1,
                        "component": ci + 1,
                        "role": comp.role,
                        "component_text": comp.text,
                        "canonical_occurrence_matches": len(found_occ),
                        "canonical_occurrence_status": json.dumps(dict(occ_status)),
                        "indexed_chunk_matches": len(found_chunks),
                        "indexed_chunk_ids": " ".join(c_ for c_, _ in found_chunks),
                        "indexed_chunk_ranks": " ".join(
                            str(rank_of.get(c_)) for c_, _ in found_chunks
                        ),
                        "indexed_chunk_decisions": " ".join(
                            str(decision_of.get(c_)) for c_, _ in found_chunks
                        ),
                        "oversized_unit_matches": len(found_over),
                        "oversized_unit_ids": " ".join(d.unit_id for d in found_over),
                        "oversized_unit_tokens": " ".join(str(d.actual_tokens) for d in found_over),
                    }
                )
            set_rows.append(comps)
        # structural reference nominations (source references recorded with the item) -- JATS paths only; PDF page/region are listed as labels
        refs = item.jats_refs if rep == "JATS" else item.pdf_refs
        ref_labels = []
        for rf in refs:
            lab = {
                "section": rf.section,
                "table": rf.table_id,
                "row": rf.row_label,
                "column": rf.column_label,
                "source_chars": len(rf.source_text or ""),
            }
            n_full = norm(rf.source_text or "")
            n_pref = n_full[:120]

            def find(nn):
                ch_ = [(c_, ch) for c_, ch in paper_chunks if nn and nn in norm(ch.rendered_text)]  # noqa: B023
                ov_ = [
                    d
                    for d in oversize  # noqa: B023
                    if nn and d.rendered_text and nn in norm(d.rendered_text)
                ]
                return ch_, ov_

            ch_, ov_ = find(n_full)
            how = "full_text"
            if not ch_ and not ov_ and n_pref:
                ch_, ov_ = find(n_pref)
                how = "first_120_chars_only"
            lab["match_basis"] = how if (ch_ or ov_) else "none"
            lab["chunks"] = [
                {
                    "chunk_id": c_,
                    "rank": rank_of.get(c_),
                    "decision": decision_of.get(c_),
                    "tokens_bge": ch.construction_tokens,
                }
                for c_, ch in ch_
            ]
            lab["oversized"] = [
                {
                    "unit_id": d.unit_id,
                    "kind": d.kind,
                    "tokens_bge": d.actual_tokens,
                    "excerpt": window(d.rendered_text, n_pref[:60], 200) if n_pref else None,
                }
                for d in ov_
            ]
            if rep == "JATS" and rf.xml_path:
                hit_occ = [
                    o
                    for o in cs.occurrences
                    if o.mapping.path
                    and (
                        o.mapping.path == rf.xml_path
                        or o.mapping.path.startswith(rf.xml_path + "/")
                    )
                ]
                lab["structural_match_occurrences"] = len(hit_occ)
                lab["structural_match_status"] = dict(
                    Counter(acc_by_id[o.occurrence_id].status for o in hit_occ)
                )
            ref_labels.append(lab)
            trace_rows.append(
                {
                    "case_id": cid,
                    "item_id": item_id,
                    "representation": rep,
                    "set": "ref",
                    "component": len(ref_labels),
                    "role": "recorded_source_passage",
                    "component_text": f"[{rf.source_chars if hasattr(rf, 'source_chars') else len(rf.source_text or '')} chars] section={rf.section}",
                    "canonical_occurrence_matches": lab.get("structural_match_occurrences", ""),
                    "canonical_occurrence_status": json.dumps(
                        lab.get("structural_match_status", {})
                    ),
                    "indexed_chunk_matches": len(ch_),
                    "indexed_chunk_ids": " ".join(c_ for c_, _ in ch_),
                    "indexed_chunk_ranks": " ".join(str(rank_of.get(c_)) for c_, _ in ch_),
                    "indexed_chunk_decisions": " ".join(str(decision_of.get(c_)) for c_, _ in ch_),
                    "oversized_unit_matches": len(ov_),
                    "oversized_unit_ids": " ".join(d.unit_id for d in ov_),
                    "oversized_unit_tokens": " ".join(str(d.actual_tokens) for d in ov_),
                }
            )
        # top-20 and assembly
        top = []
        for h in ranked.hits:
            ch = coll.by_id[h.chunk.artifact_id]
            top.append(
                {
                    "rank": h.rank,
                    "chunk_id": h.chunk.artifact_id,
                    "score": round(h.score, 3),
                    "decision": decision_of.get(h.chunk.artifact_id),
                    "tokens_bge": ch.construction_tokens,
                    "snippet": re.sub(r"\s+", " ", ch.rendered_text)[:100],
                }
            )
        n_inc = sum(t["decision"] == "included" for t in top)
        case = {
            "case_id": cid,
            "item_id": item_id,
            "representation": rep,
            "paper_id": paper,
            "question": item.question,
            "gold": item.gold.model_dump(mode="json"),
            "sets": set_rows,
            "top": top,
            "refs": ref_labels,
            "stop_reason": cr.stop_reason,
            "context_tokens": cr.generator_tokens,
            "included": n_inc,
            "oversized_units_in_paper": len(oversize),
            "paper_chunks": len(paper_chunks),
            "paper_oversized_occurrences": sum(a.status == "oversized" for a in cs.accounting),
        }
        cases.append(case)
        for t in top:
            handle_map[t["chunk_id"]] = "k" + sha(t["chunk_id"])[:7]
        key_rows.append(
            {
                "case_id": cid,
                "item_id": item_id,
                "representation": rep,
                "paper_id": paper,
                "stage_b_reason": sbj[item_id, rep]["reason"],
                "answer_class": r["answer_class"],
                "stage_b_artifact": r["stage_b_artifact"],
                "context_artifact": r["context_artifact"],
                "stage_a_label": r["stage_a_label"],
            }
        )
        tmpl.append({k: "" for k in DECISION_FIELDS} | {"case_id": cid})
    check_ok = check["context_record_matches_stage_b_judgment"] == 73
    if not check_ok:
        sys.exit(
            "context record does not match the official Stage B judgment's retrieval/context for every case"
        )

    # ---- render packets
    md = [
        "# Mechanism review packets: 73 confirmed evidence-delivery failures",
        "",
        "Read `RUBRIC.md` first. The automated trace nominates candidate passages by normalized text match; it is NOT a sufficiency judgment. Representation, answers and correctness are withheld (masking is incomplete, see rubric). Chunk handles `kXXXXXXX` map to ids in `mechanism_trace.csv`.",
        "",
    ]
    for c in cases:
        md += [
            f"## {c['case_id']}",
            "",
            f"**Question:** {c['question']}",
            "",
            f"**Gold:** `{json.dumps({k: v for k, v in c['gold'].items() if v not in (None, [], '')}, ensure_ascii=False)}`",
            "",
            f"Context facts: {c['included']} of 20 retrieved candidates included; stop `{c['stop_reason']}`; context {c['context_tokens']} Qwen tokens; paper has {c['paper_chunks']} indexed chunks and {c['oversized_units_in_paper']} oversized-excluded unit(s) ({c['paper_oversized_occurrences']} source occurrences)."
            if True
            else "",
            "",
        ]
        if c["refs"]:
            md += [
                "**Recorded source passage(s) of the item** (exact source text stored with the benchmark item; matched by normalized text):",
                "",
            ]
            for k, x in enumerate(c["refs"], 1):
                lab = (
                    f"section={x['section']!r}"
                    + (f", table={x['table']}" if x["table"] else "")
                    + (f", row={x['row']!r}" if x["row"] else "")
                    + (f", column={x['column']!r}" if x["column"] else "")
                    + f", {x['source_chars']} chars"
                )
                md.append(
                    f"- **R{k}** ({lab})"
                    + (
                        f"; structurally matched occurrences {x['structural_match_occurrences']} {x['structural_match_status']}"
                        if "structural_match_occurrences" in x
                        else ""
                    )
                )
                if x["match_basis"] == "none":
                    md.append(
                        "  - passage text found in no indexed chunk or excluded unit by automated match (not evidence of absence)"
                    )
                for m in x["chunks"]:
                    md.append(
                        f"  - in indexed chunk `{handle_map.get(m['chunk_id'], 'k' + sha(m['chunk_id'])[:7])}` ({m['tokens_bge']} tok): rank **{m['rank'] if m['rank'] else 'outside top-20'}**, assembly **{m['decision'] or '—'}** [{x['match_basis']}]"
                    )
                for m in x["oversized"]:
                    md.append(
                        f"  - in **excluded oversized unit** `{m['kind']}` ({m['tokens_bge']} BGE tokens, limit 384), id `{m['unit_id'][:14]}` [{x['match_basis']}]"
                    )
                    if m["excerpt"]:
                        md.append(f"    > {m['excerpt']}")
            md.append("")
        for si, comps in enumerate(c["sets"], 1):
            md += [f"### Alternative MSE set {si} ({len(comps)} required component(s))", ""]
            for e in comps:
                md.append(f"- **S{e['set']}.C{e['component']}** [{e['role']}] “{e['text']}”")
                md.append(
                    f"  - canonical occurrences with this text: {e['canonical_occurrence_matches']} {e['canonical_occurrence_status'] or ''}"
                )
                if not e["indexed_chunk_matches"] and not e["oversized_unit_matches"]:
                    md.append(
                        "  - indexed chunks / excluded units with this text: **none found by automated match** (not evidence of absence)"
                    )
                for m in e["indexed_chunk_matches"]:
                    md.append(
                        f"  - indexed chunk `{handle_map.get(m['chunk_id'], 'k' + sha(m['chunk_id'])[:7])}` ({m['tokens_bge']} tok): rank **{m['rank'] if m['rank'] else 'outside top-20'}**, assembly **{m['decision'] or '—'}**"
                    )
                    md.append(f"    > {m['excerpt']}")
                for m in e["oversized_unit_matches"]:
                    md.append(
                        f"  - **excluded oversized unit** `{m['kind']}` ({m['tokens_bge']} BGE tokens, limit 384), id `{m['unit_id'][:14]}`"
                    )
                    md.append(f"    > {m['excerpt']}")
            md.append("")
        md += [
            "### Retrieved top-20 and assembly",
            "",
            "| rank | chunk | score | BGE tok | assembly | start of chunk |",
            "|---:|---|---:|---:|---|---|",
        ]
        for t in c["top"]:
            md.append(
                f"| {t['rank']} | `{handle_map[t['chunk_id']]}` | {t['score']} | {t['tokens_bge']} | {t['decision']} | {t['snippet'].replace('|', '/')} |"
            )
        md.append("")
    reformulation_study.write_new(out / "reviewer/mechanism_packets.md", "\n".join(md))
    reformulation_study.write_new(out / "reviewer/RUBRIC.md", RUBRIC)
    reformulation_study.write_new(out / "reviewer/README.md", README)
    reformulation_study.write_new(
        out / "reviewer/mechanism_decision_template.csv", csv_text(tmpl, DECISION_FIELDS)
    )
    reformulation_study.write_new(out / "reviewer/mechanism_trace.csv", csv_text(trace_rows))
    reformulation_study.write_new(
        out / "reviewer/mechanism_chunk_handles.csv",
        csv_text(
            [
                {"handle": v, "chunk_id": k}
                for k, v in sorted(handle_map.items(), key=lambda kv: kv[1])
            ]
        ),
    )
    reformulation_study.write_new(
        out / "mechanism_key_unmasked_DO_NOT_OPEN_BEFORE_DECISIONS/mechanism_key.csv",
        csv_text(key_rows),
    )

    # ---- workload and neutral automated-trace descriptives (structure only; no mechanism claims)
    def comp_state(e):
        if any(m["decision"] == "included" for m in e["indexed_chunk_matches"]):
            return "text_match_in_included_chunk"
        if any(m["rank"] for m in e["indexed_chunk_matches"]):
            return "text_match_in_retrieved_not_included_chunk"
        if e["indexed_chunk_matches"]:
            return "text_match_in_indexed_chunk_not_retrieved"
        if e["oversized_unit_matches"]:
            return "text_match_only_in_oversized_excluded_unit"
        return "no_automated_match"

    ref_states = Counter()
    for c in cases:
        for x in c["refs"]:
            ref_states[
                "ref_in_included_chunk"
                if any(m["decision"] == "included" for m in x["chunks"])
                else "ref_in_retrieved_not_included_chunk"
                if any(m["rank"] for m in x["chunks"])
                else "ref_in_indexed_chunk_not_retrieved"
                if x["chunks"]
                else "ref_only_in_oversized_excluded_unit"
                if x["oversized"]
                else "ref_no_automated_match"
            ] += 1
    cs_ = Counter()
    for c in cases:
        for comps in c["sets"]:
            for e in comps:
                cs_[comp_state(e)] += 1
    wl = {
        "label": "Workload and neutral automated-trace descriptives; NOT mechanism findings",
        "verification_of_official_counts": ver,
        "cases": len(cases),
        "cases_by_n_alternative_sets": dict(Counter(len(c["sets"]) for c in cases)),
        "components_total": sum(len(s) for c in cases for s in c["sets"]),
        "automated_component_text_states_not_judgments": dict(cs_),
        "automated_recorded_source_passage_states_not_judgments": dict(ref_states),
        "recorded_source_passages_total": sum(len(c["refs"]) for c in cases),
        "packet_markdown_bytes": len("\n".join(md).encode()),
        "packet_cases": len(cases),
        "estimated_review_minutes": "see report (about 5-10 minutes per case; 73 cases)",
        "masking": "representation, arm, answers, correctness, Stage B rationale withheld; incomplete (format traces)",
        "limitations": [
            "text-match nomination can miss paraphrase, table cells split across occurrences and equations",
            "retrieval ranks beyond the retained top-20 are not available",
            "PDF_DOCLING source-region provenance is not used for nomination (text match only)",
        ],
    }
    reformulation_study.write_new(out / "mechanism_workload.json", reformulation_study.dump(wl))


def record_context_ok(cr: ContextRecord, j: dict) -> bool:
    return cr.representation == j["representation"] and len(cr.included_chunk_ids) == int(
        j["designated_chunks_included"]
    ) + int(j["other_chunks_included"])


def main(argv=None):
    data = L.EXTENSION_DATA
    rd = L.ORIGINAL_DATA / "evaluation/final_test"
    rp = L.ORIGINAL_REPOSITORY
    p = argparse.ArgumentParser()
    p.add_argument("--published", type=Path, default=rd / "stage_b_inputs_seed731902/published")
    p.add_argument("--root", type=Path, default=rd / "stage_b_inputs_seed731902/published")
    p.add_argument("--root-pub", type=Path, default=rd / "stage_a_published_seed20261124")
    p.add_argument("--canonical-root", type=Path, default=rp / "artifacts/phase8")
    p.add_argument("--extra-canonical-roots", type=Path, nargs="*", default=[])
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
    p.add_argument("--out", type=Path, default=data / f"{L.DIAGNOSTICS}/mechanism")
    build(p.parse_args(argv))


if __name__ == "__main__":
    main()
