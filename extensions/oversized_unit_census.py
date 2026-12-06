"""Oversized structural-unit exclusion census and context-assembly utilization.

Read-only on the official corpus/index/context artifacts; writes new files under <diagnostics>/index/.

  census    reconstruct and verify the whole-unit 384-BGE-token policy for every (paper, representation)
            chunk set of the confirmatory index; quantify recorded exclusions and reconstructed denominators
  context   verify that the 610 original contexts reproduce from retained rankings/chunks with the exact Qwen
            counter; quantify budget utilization, stop-on-overflow and later-candidate feasibility
"""

import argparse
import csv
import io
import itertools
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import locations as L
import reformulation_study

from biorag_repro.core.hashing import sha256_bytes
from biorag_repro.core.storage import read_project_json
from biorag_repro.documents.models import CanonicalDocument
from biorag_repro.retrieval import bm25, chunking, context
from biorag_repro.retrieval.models import ChunkSet, ContextRecord, RankedRetrieval
from biorag_repro.retrieval.validation import load_configuration

REPS = reformulation_study.REPRESENTATIONS
LIMIT = 384
BUDGET = 2048
TOKEN_BINS = [0, 32, 64, 128, 192, 256, 320, 384, 512, 768, 1024, 2048, 4096, 10**9]


def csv_text(rows, fields=None):
    fields = fields or list(rows[0])
    b = io.StringIO()
    w = csv.DictWriter(b, fields, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return b.getvalue()


def quantiles(v):
    if not v:
        return None
    s = sorted(v)
    q = lambda p: s[min(len(s) - 1, int(p * (len(s) - 1) + 0.5))]
    return {
        "n": len(s),
        "min": s[0],
        "p05": q(0.05),
        "p25": q(0.25),
        "median": statistics.median(s),
        "p75": q(0.75),
        "p95": q(0.95),
        "max": s[-1],
        "mean": sum(s) / len(s),
        "sum": sum(s),
    }


def hist(v):
    out = {}
    for lo, hi in itertools.pairwise(TOKEN_BINS):
        out[f"{lo}-{hi if hi < 10**9 else 'inf'}"] = (
            sum(lo < x <= hi for x in v) if lo else sum(x <= hi for x in v)
        )
    return out


class Env:
    def __init__(self, a):
        self.root = a.published
        self.pkg = json.loads((a.published.parent / "contexts.json").read_bytes())
        self.canon_roots = [a.canonical_root, *a.extra_canonical_roots]
        self.bge_root = a.bge_root
        self.qwen_root = a.qwen_root
        with open(a.table, encoding="utf-8") as handle:
            self.final_papers = {r["paper_id"] for r in csv.DictReader(handle)}

    def canonical(self, ref):
        """Canonical document by recorded logical path, searched across the retained roots; the recorded SHA-256 is always verified."""
        for r in self.canon_roots:
            if (r / ref.logical_ref).exists():
                return read_project_json(r / ref.logical_ref, ref.sha256, CanonicalDocument)
        sys.exit(f"canonical document not found in any retained root: {ref.logical_ref}")

    def index(self, rep):
        (e,) = (
            i
            for i in self.pkg["header"]["indexes"]
            if (i["arm"], i["representation"]) == ("confirmatory", rep)
        )
        return e, read_project_json(
            self.root / e["index"]["logical_ref"], e["index"]["sha256"], bm25.Bm25Index
        )


# ------------------------------------------------------------------------------ census ----


def run_census(env: Env, out: Path) -> None:
    rows, excl_rows, chunk_len, unit_len = [], [], defaultdict(list), defaultdict(list)
    validation = {
        "chunk_sets": 0,
        "chunk_set_reproduced_exactly": 0,
        "recorded_oversized_equals_reconstructed": 0,
        "recorded_oversized_text_and_tokens_equal": 0,
        "chunk_construction_tokens_equal_recount": 0,
        "chunks": 0,
    }
    counter = None
    for rep in REPS:
        _, idx = env.index(rep)
        for ref in idx.chunk_sets:
            cs = read_project_json(env.root / ref.logical_ref, ref.sha256, ChunkSet)
            paper = cs.input.paper_id
            settings = load_configuration(cs.configuration, env.root)
            if (
                settings.chunk_tokens != LIMIT
                or settings.oversized_policy != "diagnose_without_truncation"
                or settings.unit_policy != "complete_units"
            ):
                sys.exit("chunking settings differ from the 384-token whole-unit policy")
            if counter is None:
                counter = chunking.load_construction_counter(settings, env.bge_root)
            doc = env.canonical(cs.input.canonical)
            res = chunking.chunk_document(doc, cs.input, cs.configuration, settings, counter)
            validation["chunk_sets"] += 1
            validation["chunk_set_reproduced_exactly"] += res.chunk_set == cs
            occ = chunking.discover_occurrences(doc, cs.input.canonical)
            units = chunking.render_units(doc, occ, settings.chunking_algorithm)
            recorded = {d.unit_id: d for d in cs.diagnostics if d.code == "oversized"}
            recon = {}
            for u in units:
                if u.unsupported_reason is None:
                    n = counter(u.context + u.text)
                    unit_len[rep, paper].append(n)
                    if n > LIMIT:
                        recon[u.unit_id] = (u, n)
            validation["recorded_oversized_equals_reconstructed"] += set(recorded) == set(recon)
            validation["recorded_oversized_text_and_tokens_equal"] += all(
                recorded[k].actual_tokens == recon[k][1]
                and recorded[k].rendered_text == recon[k][0].context + recon[k][0].text
                for k in recorded
                if k in recon
            ) and set(recorded) == set(recon)
            for c in res.chunks:
                chunk_len[rep, paper].append(c.construction_tokens)
                validation["chunks"] += 1
                validation["chunk_construction_tokens_equal_recount"] += (
                    counter(c.rendered_text) == c.construction_tokens
                )
            supported = [u for u in units if u.unsupported_reason is None]
            unsupported = [u for u in units if u.unsupported_reason is not None]
            tok_all = [counter(u.context + u.text) for u in supported]
            exc = [(u, n) for u, n in zip(supported, tok_all, strict=True) if n > LIMIT]
            acc = Counter(a.status for a in cs.accounting)
            rows.append(
                {
                    "representation": rep,
                    "paper_id": paper,
                    "contributing_final_test": paper in env.final_papers,
                    "units_total": len(units),
                    "units_unsupported": len(unsupported),
                    "units_eligible_supported": len(supported),
                    "units_oversized_excluded": len(exc),
                    "exclusion_rate_of_eligible": len(exc) / len(supported) if supported else None,
                    "tokens_all_eligible_units": sum(tok_all),
                    "tokens_excluded_units": sum(n for _, n in exc),
                    "token_mass_excluded_share": sum(n for _, n in exc) / sum(tok_all)
                    if tok_all
                    else None,
                    "chunks_indexed": len(res.chunks),
                    "occurrences_total": len(cs.occurrences),
                    "occ_included": acc["included"],
                    "occ_oversized": acc["oversized"],
                    "occ_unsupported": acc["unsupported"],
                    "occ_nontextual": acc["nontextual"],
                    "recorded_oversized_diagnostics": len(recorded),
                }
            )
            for u, n in exc:
                excl_rows.append(
                    {
                        "representation": rep,
                        "paper_id": paper,
                        "contributing_final_test": paper in env.final_papers,
                        "unit_id": u.unit_id,
                        "unit_kind": u.kind,
                        "bge_tokens_context_plus_text": n,
                        "over_limit_by": n - LIMIT,
                        "ratio_to_limit": round(n / LIMIT, 3),
                        "source_node_count": len(u.source_node_ids),
                        "content_occurrences": len(
                            {c.occurrence_id for c in u.contributors if c.usage == "content"}
                        ),
                        "chars": len(u.context + u.text),
                        "text_sha256": sha256_bytes((u.context + u.text).encode())[:16],
                        "recorded_in_chunk_set_diagnostics": u.unit_id in recorded,
                    }
                )
    ok = {
        k: (
            validation[k] == validation["chunk_sets"]
            if k != "chunks" and k != "chunk_construction_tokens_equal_recount"
            else True
        )
        for k in validation
    }
    ok["chunk_construction_tokens_equal_recount"] = (
        validation["chunk_construction_tokens_equal_recount"] == validation["chunks"]
    )
    if not all(v for k, v in ok.items()):
        sys.exit(f"reconstruction does not reproduce the recorded chunk sets: {validation}")

    def agg(sel):
        if not sel:
            return None
        el = sum(r["units_eligible_supported"] for r in sel)
        ex = sum(r["units_oversized_excluded"] for r in sel)
        ta, te = (
            sum(r["tokens_all_eligible_units"] for r in sel),
            sum(r["tokens_excluded_units"] for r in sel),
        )
        ot = sum(r["occurrences_total"] for r in sel)
        return {
            "paper_representation_cells": len(sel),
            "papers": len({r["paper_id"] for r in sel}),
            "units_eligible_supported": el,
            "units_oversized_excluded": ex,
            "exclusion_rate_of_eligible_units": ex / el,
            "units_unsupported": sum(r["units_unsupported"] for r in sel),
            "tokens_all_eligible_units": ta,
            "tokens_excluded_units": te,
            "excluded_token_share_of_eligible_unit_tokens": te / ta,
            "chunks_indexed": sum(r["chunks_indexed"] for r in sel),
            "occurrences_total": ot,
            "occurrences_in_oversized_units": sum(r["occ_oversized"] for r in sel),
            "occurrences_included": sum(r["occ_included"] for r in sel),
            "occurrences_nontextual": sum(r["occ_nontextual"] for r in sel),
            "papers_with_at_least_one_exclusion": len(
                {r["paper_id"] for r in sel if r["units_oversized_excluded"]}
            ),
        }

    summary = {
        "label": "Oversized structural-unit exclusion census. RECORDED = ChunkSet.diagnostics (code=oversized) in the retained confirmatory chunk sets. RECONSTRUCTED = eligible-unit denominators, unit kinds and token lengths from re-running the original unit renderer on the retained canonical documents; validated against the record below.",
        "policy": {
            "limit_bge_tokens": LIMIT,
            "rule": "a rendered unit whose (context prefix + unit text) exceeds 384 tokens of the pinned BAAI/bge-base-en-v1.5 tokenizer (tokenizers 0.22.2, add_special_tokens=False, no padding, no truncation) is excluded whole (oversized_policy=diagnose_without_truncation, unit_policy=complete_units, algorithm canonical_whole_units_v2); a unit is never shortened or split; adjacent units are packed up to 384 tokens within one scope/context",
            "eligible_unit_definition": "rendered units with no unsupported_reason; 'unsupported' units are reported separately and not in the denominator",
        },
        "validation": {**validation, "all_pass": True},
        "full_corpus": {c: agg([r for r in rows if r["representation"] == c]) for c in REPS}
        | {"both": agg(rows)},
        "contributing_final_test": {
            c: agg([r for r in rows if r["representation"] == c and r["contributing_final_test"]])
            for c in REPS
        }
        | {"both": agg([r for r in rows if r["contributing_final_test"]])},
        "non_contributing_papers": sorted(
            {r["paper_id"] for r in rows if not r["contributing_final_test"]}
        ),
        "by_unit_kind": {},
        "excluded_unit_token_length": {},
        "eligible_unit_token_length": {},
        "indexed_chunk_length": {},
        "excluded_unit_token_histogram": {},
        "indexed_chunk_histogram": {},
        "eligible_unit_histogram": {},
    }
    for scope_name, keep in (
        ("full_corpus", lambda p: True),
        ("contributing_final_test", lambda p: p in env.final_papers),
    ):
        for c in REPS:
            ex = [
                r["bge_tokens_context_plus_text"]
                for r in excl_rows
                if r["representation"] == c and keep(r["paper_id"])
            ]
            ul = [n for (rp, p), v in unit_len.items() if rp == c and keep(p) for n in v]
            cl = [n for (rp, p), v in chunk_len.items() if rp == c and keep(p) for n in v]
            k = f"{scope_name}|{c}"
            summary["excluded_unit_token_length"][k] = quantiles(ex)
            summary["eligible_unit_token_length"][k] = quantiles(ul)
            summary["indexed_chunk_length"][k] = quantiles(cl)
            summary["excluded_unit_token_histogram"][k] = hist(ex)
            summary["indexed_chunk_histogram"][k] = hist(cl)
            summary["eligible_unit_histogram"][k] = hist(ul)
            kinds = Counter(
                r["unit_kind"]
                for r in excl_rows
                if r["representation"] == c and keep(r["paper_id"])
            )
            summary["by_unit_kind"][k] = {"excluded_by_kind": dict(kinds)}
    # eligible by kind needs the unit kinds: recount in a second light pass over unit kinds
    summary["note_eligible_by_kind"] = (
        "see unit_kind_census.csv (eligible, excluded and rate by unit kind, representation, scope)"
    )
    reformulation_study.write_new(out / "census_by_paper_representation.csv", csv_text(rows))
    reformulation_study.write_new(out / "excluded_units.csv", csv_text(excl_rows))
    reformulation_study.write_new(out / "census_summary.json", reformulation_study.dump(summary))
    # histogram source data (figure)
    hs = []
    for kind in (
        "eligible_unit_histogram",
        "excluded_unit_token_histogram",
        "indexed_chunk_histogram",
    ):
        for k, h in summary[kind].items():
            for b, n in h.items():
                hs.append(
                    {
                        "distribution": kind.replace("_histogram", ""),
                        "scope_representation": k,
                        "bin_tokens": b,
                        "count": n,
                    }
                )
    reformulation_study.write_new(out / "length_histogram_source_data.csv", csv_text(hs))


def kind_census(env: Env, out: Path) -> None:
    """Eligible / excluded units by kind (second pass; pure reconstruction)."""
    counter = None
    cells = defaultdict(lambda: [0, 0])
    for rep in REPS:
        _, idx = env.index(rep)
        for ref in idx.chunk_sets:
            cs = read_project_json(env.root / ref.logical_ref, ref.sha256, ChunkSet)
            settings = load_configuration(cs.configuration, env.root)
            counter = counter or chunking.load_construction_counter(settings, env.bge_root)
            doc = env.canonical(cs.input.canonical)
            units = chunking.render_units(
                doc,
                chunking.discover_occurrences(doc, cs.input.canonical),
                settings.chunking_algorithm,
            )
            for u in units:
                if u.unsupported_reason is not None:
                    continue
                for scope, ok in (
                    ("full_corpus", True),
                    ("contributing_final_test", cs.input.paper_id in env.final_papers),
                ):
                    if ok:
                        cells[scope, rep, u.kind][0] += 1
                        cells[scope, rep, u.kind][1] += counter(u.context + u.text) > LIMIT
    rows = [
        {
            "scope": s,
            "representation": r,
            "unit_kind": k,
            "eligible_units": v[0],
            "oversized_excluded": v[1],
            "exclusion_rate": v[1] / v[0],
        }
        for (s, r, k), v in sorted(cells.items())
    ]
    reformulation_study.write_new(out / "unit_kind_census.csv", csv_text(rows))


# ------------------------------------------------------------------------------ context ---


def run_context(env: Env, out: Path) -> None:
    count = context.QwenCounter(env.qwen_root, context.tokenizer_snapshot())
    recs = [r for r in env.pkg["records"] if r["matrix_arm"] == "confirmatory"]
    if len(recs) != 610:
        sys.exit("expected 610 confirmatory context records")
    rows, repro = [], Counter()
    for rep in REPS:
        with chunking.verified_once():
            coll = reformulation_study.Collection(env.root, env.pkg, rep)
            for r in (x for x in recs if x["condition"] == rep):
                cr = read_project_json(
                    env.root / r["context_record"]["logical_ref"],
                    r["context_record"]["sha256"],
                    ContextRecord,
                )
                ranked = read_project_json(
                    env.root / cr.retrieval.logical_ref, cr.retrieval.sha256, RankedRetrieval
                )
                cands = [coll.by_id[h.chunk.artifact_id] for h in ranked.hits]
                decisions, text, tokens, stop = context.pack(cands, count)
                repro["contexts"] += 1
                repro["decisions_equal"] += decisions == cr.decisions
                repro["text_equal_to_record"] += text == cr.exact_context
                repro["text_equal_to_frozen_package"] += text == r["context"]
                repro["tokens_equal"] += tokens == cr.generator_tokens == int(r["context_tokens"])
                repro["stop_equal"] += stop == cr.stop_reason
                repro["included_equal"] += (
                    [d.chunk_id for d in decisions if d.decision == "included"]
                    == cr.included_chunk_ids
                    == r.get("included_chunk_ids", cr.included_chunk_ids)
                )
                repro["count_of_text_equals_tokens"] += (
                    count(cr.exact_context) == cr.generator_tokens
                )
                # ---- diagnostics from the retained (verified) records
                dec = cr.decisions
                inc = [d for d in dec if d.decision == "included"]
                dup = [d for d in dec if d.decision == "duplicate"]
                nf = next((d for d in dec if d.decision == "nonfitting"), None)
                row = {
                    "item_id": r["item_id"],
                    "paper_id": r["paper_id"],
                    "representation": rep,
                    "answer_class": r["answer_class"],
                    "candidates": len(cands),
                    "stop_reason": cr.stop_reason,
                    "context_tokens": cr.generator_tokens,
                    "budget": BUDGET,
                    "unused_tokens": BUDGET - cr.generator_tokens,
                    "utilization": cr.generator_tokens / BUDGET,
                    "included_chunks": len(inc),
                    "duplicate_candidates": len(dup),
                    "first_nonfitting_rank": nf.rank if nf else None,
                }
                kept = {context._same_evidence(coll.by_id[d.chunk_id]) for d in inc}
                if nf:
                    ch = coll.by_id[nf.chunk_id]
                    wrapped = "[evidence]\n" + ch.rendered_text + "\n[/evidence]"
                    proposed = cr.exact_context + "\n\n" + wrapped if cr.exact_context else wrapped
                    measured = count(proposed)
                    row.update(
                        {
                            "nonfitting_chunk_qwen_tokens_wrapped": count(wrapped),
                            "nonfitting_chunk_bge_tokens": ch.construction_tokens,
                            "nonfitting_marginal_tokens": measured - cr.generator_tokens,
                            "nonfitting_overflow_tokens": measured - BUDGET,
                            "nonfitting_proposed_total": measured,
                        }
                    )
                    later = [d for d in dec if d.rank > nf.rank]
                    fits, dups, fit_ranks = 0, 0, []
                    for d in later:
                        c2 = coll.by_id[d.chunk_id]
                        if context._same_evidence(c2) in kept:
                            dups += 1
                            continue
                        w2 = "[evidence]\n" + c2.rendered_text + "\n[/evidence]"
                        if count(cr.exact_context + "\n\n" + w2) <= BUDGET:
                            fits += 1
                            fit_ranks.append(d.rank)
                    row.update(
                        {
                            "later_candidates": len(later),
                            "later_duplicates_of_included": dups,
                            "later_candidates_independently_fitting": fits,
                            "first_fitting_later_rank": fit_ranks[0] if fit_ranks else None,
                            "smallest_later_candidate_marginal": None,
                        }
                    )
                    mins = []
                    for d in later:
                        c2 = coll.by_id[d.chunk_id]
                        if context._same_evidence(c2) in kept:
                            continue
                        mins.append(
                            count(
                                cr.exact_context
                                + "\n\n[evidence]\n"
                                + c2.rendered_text
                                + "\n[/evidence]"
                            )
                            - cr.generator_tokens
                        )
                    row["smallest_later_candidate_marginal"] = min(mins) if mins else None
                rows.append(row)
    n = repro["contexts"]
    checks = {
        k: repro[k] == n
        for k in (
            "decisions_equal",
            "text_equal_to_record",
            "text_equal_to_frozen_package",
            "tokens_equal",
            "stop_equal",
            "included_equal",
            "count_of_text_equals_tokens",
        )
    }
    if not all(checks.values()):
        sys.exit(f"original contexts not reproduced: {dict(repro)}")

    def block(sel):
        return {
            "contexts": len(sel),
            "stop_reason": dict(Counter(r["stop_reason"] for r in sel)),
            "context_tokens": quantiles([r["context_tokens"] for r in sel]),
            "unused_tokens": quantiles([r["unused_tokens"] for r in sel]),
            "utilization": quantiles([r["utilization"] for r in sel]),
            "included_chunks": quantiles([r["included_chunks"] for r in sel]),
            "contexts_with_duplicates_skipped": sum(r["duplicate_candidates"] > 0 for r in sel),
        }

    sn = [r for r in rows if r["stop_reason"] == "first_nonfitting"]
    res = {
        "label": "Context-assembly utilization diagnostics for the 610 original confirmatory contexts (305 items x 2 representations). Feasibility diagnostic only: NOT an evaluation of an alternative assembly policy; no alternative context was generated for any experiment.",
        "reproduction": {
            "contexts": n,
            "all_pass": True,
            **checks,
            "method": "re-ran the original context.pack on the retained ranked candidates and chunk records with the exact pinned Qwen3-8B tokenizer (no special tokens, evidence wrappers, 2048 budget, first-nonfitting stop, top-20, dedup by text+provenance); compared decisions, exact text, token count, stop reason and included ids with the retained ContextRecord and the frozen collection package",
        },
        "policy": {
            "budget_tokens": BUDGET,
            "candidates_considered": 20,
            "serialization": "'[evidence]\\n' + chunk text + '\\n[/evidence]' joined by '\\n\\n'",
            "stop": "first candidate whose proposed context exceeds the budget stops packing (remaining candidates not_processed)",
        },
        "all": block(rows),
        "by_representation": {
            c: block([r for r in rows if r["representation"] == c]) for c in REPS
        },
        "first_nonfitting": {
            "contexts": len(sn),
            "rank_of_first_nonfitting": quantiles([r["first_nonfitting_rank"] for r in sn]),
            "rank_distribution": dict(
                sorted(Counter(r["first_nonfitting_rank"] for r in sn).items())
            ),
            "nonfitting_chunk_qwen_tokens_wrapped": quantiles(
                [r["nonfitting_chunk_qwen_tokens_wrapped"] for r in sn]
            ),
            "nonfitting_chunk_bge_tokens": quantiles(
                [r["nonfitting_chunk_bge_tokens"] for r in sn]
            ),
            "overflow_tokens_beyond_budget": quantiles(
                [r["nonfitting_overflow_tokens"] for r in sn]
            ),
            "marginal_tokens_needed": quantiles([r["nonfitting_marginal_tokens"] for r in sn]),
            "unused_capacity_at_stop": quantiles([r["unused_tokens"] for r in sn]),
            "by_representation": {
                c: len([r for r in sn if r["representation"] == c]) for c in REPS
            },
            "subsequent_candidates": {
                "contexts_with_later_candidates": sum(r["later_candidates"] > 0 for r in sn),
                "later_candidates_total": sum(r["later_candidates"] for r in sn),
                "contexts_with_at_least_one_independently_fitting_later_candidate": sum(
                    (r["later_candidates_independently_fitting"] or 0) > 0 for r in sn
                ),
                "later_candidates_independently_fitting_total": sum(
                    r["later_candidates_independently_fitting"] or 0 for r in sn
                ),
                "later_candidates_duplicate_of_included_total": sum(
                    r["later_duplicates_of_included"] or 0 for r in sn
                ),
                "first_fitting_rank_distribution": dict(
                    sorted(
                        Counter(
                            r["first_fitting_later_rank"]
                            for r in sn
                            if r["first_fitting_later_rank"]
                        ).items()
                    )
                ),
                "smallest_later_marginal": quantiles(
                    [
                        r["smallest_later_candidate_marginal"]
                        for r in sn
                        if r["smallest_later_candidate_marginal"] is not None
                    ]
                ),
                "caveat": "each later candidate is tested independently against the ACTUAL assembled context (same serialization, dedup and 2048 limit); sequential interactions of a hypothetical skip-and-continue policy are not simulated; fitting says nothing about whether the candidate is evidence-bearing",
            },
        },
        "interpretation_limits": [
            "utilization is of the evidence budget (2048 Qwen tokens), not the model's full prompt length",
            "a later candidate that fits is a feasibility fact, not evidence that including it would improve evidence delivery or correctness",
        ],
    }
    reformulation_study.write_new(
        out / "context_utilization_summary.json", reformulation_study.dump(res)
    )
    reformulation_study.write_new(
        out / "context_utilization_by_context.csv",
        csv_text(
            rows,
            sorted(
                {k for r in rows for k in r},
                key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99,
            ),
        ),
    )


def main(argv=None):
    data = L.EXTENSION_DATA
    rd = L.ORIGINAL_DATA / "evaluation/final_test"
    rp = L.ORIGINAL_REPOSITORY
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("census", "kinds", "context"))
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
    p.add_argument("--out", type=Path, default=data / f"{L.DIAGNOSTICS}/index")
    a = p.parse_args(argv)
    env = Env(a)
    {"census": run_census, "kinds": kind_census, "context": run_context}[a.command](env, a.out)


if __name__ == "__main__":
    main()
