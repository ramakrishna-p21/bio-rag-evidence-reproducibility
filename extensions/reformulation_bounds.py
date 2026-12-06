"""Reformulation sensitivity: unresolved-evidence bounds, Stage C scorer-audit packets, descriptive summaries.

Subcommands (each writes new files only; delete <sensitivity>/<name>/ to rerun):
  bounds        extreme/common-status scenarios, independent verification, per-question evaluability
  audit         masked audit packets for every deterministic-incorrect observation + a seeded
                sample of deterministic-correct observations (no semantic judgment is made)
  descriptive   descriptive question-level summaries and conditional rates with cluster CIs

reformulation integration files, frozen scoring rules and all scientific judgments are read, never changed.
"""

import argparse
import csv
import hashlib
import io
import json
import random
import statistics
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import locations as L
import reformulation_study
import review_packets

from biorag_repro.benchmark.models import BenchmarkItem
from biorag_repro.evaluation.answer_scoring import normalized_answer, score_answer

REPS = reformulation_study.REPRESENTATIONS
SEED = reformulation_study.SEED
CORRECT_AUDIT_SEED = 20261201
CORRECT_AUDIT_SIZE = 40
CORRECT_AUDIT_MIN_PER_CLASS = 3

CONTRACT = {  # frozen scoring-rule text per reason (rules v2); descriptive, not a new rule
    "abstained": "Rules v2: the model reported abstained=true; scored incorrect without comparison to gold.",
    "unparseable": "Rules v2: output did not parse under short_answer_json_v1; scored incorrect.",
    "answer_shape_mismatch": "Rules v2: for a non-set gold a list answer must contain exactly one element; "
    "any other length is scored incorrect before the content is compared with gold.",
    "value_mismatch": "Rules v2: quantities are compared as exact rationals (no tolerance); a value that "
    "differs from the gold value (after unit conversion) is incorrect.",
    "no_numeric_value": "Rules v2: a quantity answer containing no digit is incorrect.",
    "entity_not_approved": "Rules v2: an entity answer is correct only if it is an approved name of the item.",
    "correct": "Rules v2: deterministic match with the frozen gold.",
}
CLASSES = (
    "scientific_error",
    "format_or_scorer_limitation",
    "substantively_acceptable_answer",
    "ambiguous_or_cannot_decide",
    "needs_discussion",
)


# ---- shared loading ----------------------------------------------------------------------


def read(path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def csv_text(rows: list[dict], fields: list[str] | None = None) -> str:
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=fields or list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def rewrites(rows):
    return [r for r in rows if r["variant"] == "rewrite"]


# ---- 1. bounds ---------------------------------------------------------------------------

SCENARIOS = {
    "common_unresolved_as_not_delivered": {"JATS": "not_delivered", "PDF_DOCLING": "not_delivered"},
    "common_unresolved_as_delivered": {"JATS": "delivered", "PDF_DOCLING": "delivered"},
    "extreme_lower_bound": {"JATS": "not_delivered", "PDF_DOCLING": "delivered"},
    "extreme_upper_bound": {"JATS": "delivered", "PDF_DOCLING": "not_delivered"},
}


def impute(rows: list[dict], fill: dict[str, str]) -> list[dict]:
    return [
        {
            **r,
            "stage_b_status": fill[r["condition"]]
            if r["stage_b_status"] == "unresolved"
            else r["stage_b_status"],
        }
        for r in rows
    ]


def independent_diff(rows: list[dict], fill: dict[str, str] | None, resamples=10_000) -> dict:
    """Re-derivation without reformulation_study.summarize: exact fractions, own pairing, own bootstrap loop."""
    by: dict = defaultdict(lambda: defaultdict(dict))
    for r in rewrites(rows):
        by[r["item_id"]][r["ext_id"]][r["condition"]] = r["stage_b_status"]
    diffs, pairs = [], 0
    for item in sorted(by):
        terms = []
        for wording in by[item].values():
            st = {}
            for c in REPS:
                s = wording[c]
                if s == "unresolved" and fill:
                    s = fill[c]
                st[c] = s
            if all(s in ("delivered", "not_delivered") for s in st.values()):
                terms.append(
                    Fraction(st["JATS"] == "delivered") - Fraction(st["PDF_DOCLING"] == "delivered")
                )
        pairs += len(terms)
        if terms:
            diffs.append(sum(terms) / len(terms))
    rng = random.Random(SEED)
    n = len(diffs)
    fl = [float(d) for d in diffs]
    draws = sorted(sum(rng.choices(fl, k=n)) / n for _ in range(resamples))
    return {
        "pairs": pairs,
        "questions": n,
        "mean": float(sum(diffs) / n),
        "ci": [draws[int(0.025 * resamples)], draws[int(0.975 * resamples) - 1]],
    }


def per_question_evaluability(rows: list[dict]) -> list[dict]:
    q: dict = defaultdict(list)
    for r in rows:
        q[r["item_id"]].append(r)
    out = []
    for item, rs in sorted(q.items()):
        rec = {
            "item_id": item,
            "paper_id": rs[0]["paper_id"],
            "answer_class": rs[0]["answer_class"],
        }
        rw = rewrites(rs)
        rec["planned_rewrites"] = len({r["ext_id"] for r in rw})
        wording: dict = defaultdict(dict)
        for r in rw:
            wording[r["ext_id"]][r["condition"]] = r
        for c in REPS:
            b = Counter(r["stage_b_status"] for r in rw if r["condition"] == c)
            s = Counter(r["stage_c_status"] for r in rw if r["condition"] == c)
            rec[f"{c}_evidence_delivered"] = b["delivered"]
            rec[f"{c}_evidence_not_delivered"] = b["not_delivered"]
            rec[f"{c}_evidence_unresolved"] = b["unresolved"]
            rec[f"{c}_correct"] = s["correct"]
            rec[f"{c}_incorrect"] = s["incorrect"]
            rec[f"{c}_correct_other_status"] = sum(
                v for k, v in s.items() if k not in ("correct", "incorrect")
            )
            o = next((r for r in rs if r["variant"] == "original" and r["condition"] == c), None)
            rec[f"{c}_original_evidence"] = o["stage_b_status"] if o else ""
            rec[f"{c}_original_correct"] = o["stage_c_status"] if o else ""
        for name, col, ok in (
            ("evidence", "stage_b_status", ("delivered", "not_delivered")),
            ("correct", "stage_c_status", ("correct", "incorrect")),
        ):
            rec[f"paired_evaluable_{name}"] = sum(
                all(w[c][col] in ok for c in REPS) for w in wording.values()
            )
        rec["zero_evaluable_evidence_pairs"] = rec["paired_evaluable_evidence"] == 0
        rec["zero_evaluable_correct_pairs"] = rec["paired_evaluable_correct"] == 0
        out.append(rec)
    return out


def category(counts: tuple[int, int, int]) -> str:
    """Evidence pattern for one (question, representation) over ALL planned rewrites."""
    d, n, u = counts
    if d and n:
        return "mixed_among_evaluable" + ("_with_unresolved" if u else "")
    if d:
        return "all_delivered" if not u else "all_evaluable_delivered_with_unresolved"
    if n:
        return "all_not_delivered" if not u else "all_evaluable_not_delivered_with_unresolved"
    return "all_unresolved"


def run_bounds(args) -> None:
    out = args.out / "bounds"
    rows = read(args.reformulation / "final_observations.csv")
    reform = json.loads((args.reformulation / "statistical_summary_n30.json").read_bytes())
    p10_bounds = json.loads(
        (args.reformulation / "sensitivity_unresolved_bounds.json").read_bytes()
    )
    summary = {"primary_complete_case": reformulation_study.summarize(rows)["outcomes"]["evidence"]}
    for name, fill in SCENARIOS.items():
        summary[name] = reformulation_study.summarize(impute(rows, fill))["outcomes"]["evidence"]
    correct = reformulation_study.summarize(rows)["outcomes"]["correct"]

    # independent verification against the production summarizer and against reformulation integration
    checks = {}
    ind = {"primary_complete_case": independent_diff(rows, None)}
    for name, fill in SCENARIOS.items():
        ind[name] = independent_diff(rows, fill)
    for name, v in ind.items():
        s = summary[name]
        checks[f"{name}: independent point estimate equals pipeline"] = (
            abs(v["mean"] - s["mean_jats_minus_pdf"]) < 1e-12
        )
        checks[f"{name}: independent bootstrap CI equals pipeline"] = all(
            abs(a - b) < 1e-12 for a, b in zip(v["ci"], s["bootstrap_95"], strict=True)
        )
        checks[f"{name}: pairs equal pipeline"] = v["pairs"] == s["paired_evaluable_rewrites"]
    checks["primary equals reformulation integration (mean, CI, pairs)"] = (
        summary["primary_complete_case"] == reform["paired_difference_jats_minus_pdf"]["evidence"]
    )
    checks[
        "common-status scenarios equal reformulation integration sensitivity_unresolved_bounds.json"
    ] = all(
        summary[k] == p10_bounds[k.replace("common_", "")]
        for k in ("common_unresolved_as_not_delivered", "common_unresolved_as_delivered")
    )
    checks["extreme scenarios use all 720 pairs and 24 questions"] = all(
        summary[k]["paired_evaluable_rewrites"] == 720
        and summary[k]["contributing_base_questions"] == 24
        for k in ("extreme_lower_bound", "extreme_upper_bound")
    )
    checks["correctness paired estimate equals reformulation integration"] = (
        correct == reform["paired_difference_jats_minus_pdf"]["correct"]
    )
    lo, hi = summary["extreme_lower_bound"], summary["extreme_upper_bound"]
    checks["lower bound < every other scenario's estimate < upper bound (or equal)"] = all(
        lo["mean_jats_minus_pdf"] - 1e-12
        <= summary[k]["mean_jats_minus_pdf"]
        <= hi["mean_jats_minus_pdf"] + 1e-12
        for k in summary
    )
    # exhaustive-extremality argument: every unresolved cell moves a question's difference by at most
    # +-1/30 per wording, so each extreme is attained by assigning every unresolved cell its worst/best status
    checks["expected approx -12.22 and -3.47 percentage points"] = (
        abs(100 * lo["mean_jats_minus_pdf"] + 12.22) < 0.005
        and abs(100 * hi["mean_jats_minus_pdf"] + 3.47) < 0.005
    )

    # denominators: rates re-derived from the observation table vs reformulation integration summary
    rt = reform["rate_table"]
    for variant in ("rewrite", "original"):
        for c in REPS:
            sel = [r for r in rows if r["variant"] == variant and r["condition"] == c]
            b, s = (
                Counter(r["stage_b_status"] for r in sel),
                Counter(r["stage_c_status"] for r in sel),
            )
            cell = rt[f"{variant}|{c}"]
            ev, co = b["delivered"] + b["not_delivered"], s["correct"] + s["incorrect"]
            checks[f"{variant}|{c}: planned/evaluable denominators and rates"] = (
                cell["planned"] == len(sel)
                and cell["evidence_evaluable"] == ev
                and cell["correct_evaluable"] == co
                and abs(cell["evidence_delivered_rate"] - b["delivered"] / ev) < 1e-12
                and abs(cell["correct_rate"] - s["correct"] / co) < 1e-12
            )
    evq = per_question_evaluability(rows)
    pq = reform["per_question"]
    for o, key in (
        ("evidence", "paired_evaluable_evidence"),
        ("correct", "paired_evaluable_correct"),
    ):
        checks[f"{o}: per-question paired denominators equal reformulation integration"] = all(
            r[key] == pq[r["item_id"]][o]["paired_evaluable"] for r in evq
        )
    checks["no base question has zero evaluable pairs (evidence, correctness)"] = not any(
        r["zero_evaluable_evidence_pairs"] or r["zero_evaluable_correct_pairs"] for r in evq
    )
    # stability patterns use paired complete cases; reconcile with the representation-specific view
    cats = {
        c: Counter(
            category(
                (
                    r[f"{c}_evidence_delivered"],
                    r[f"{c}_evidence_not_delivered"],
                    r[f"{c}_evidence_unresolved"],
                )
            )
            for r in evq
        )
        for c in REPS
    }
    ccat = {
        c: Counter(
            "all_correct"
            if r[f"{c}_incorrect"] == 0 and r[f"{c}_correct"]
            else "all_incorrect"
            if r[f"{c}_correct"] == 0
            else "mixed"
            for r in evq
        )
        for c in REPS
    }
    unres = {c: [r[f"{c}_evidence_unresolved"] for r in evq] for c in REPS}
    miss = {
        c: {
            "unresolved_total": sum(unres[c]),
            "questions_with_any_unresolved": sum(u > 0 for u in unres[c]),
            "max_unresolved_in_one_question": max(unres[c]),
            "questions_with_zero_evaluable_rewrites": sum(
                r[f"{c}_evidence_delivered"] + r[f"{c}_evidence_not_delivered"] == 0 for r in evq
            ),
        }
        for c in REPS
    }
    paired_dropped = [r["planned_rewrites"] - r["paired_evaluable_evidence"] for r in evq]
    result = {
        "label": "reformulation sensitivity corrected sensitivity of the representation contrast (JATS - PDF_DOCLING) to unresolved evidence; SECONDARY, exploratory",
        "definitions": {
            "primary_complete_case": "PRIMARY estimate: only rewrites with both representations judged delivered/not_delivered (667 of 720 pairs).",
            "extreme_lower_bound / extreme_upper_bound": "Partial-identification bounds on the point estimate over ALL 720 pairs: lower = unresolved JATS counted not delivered AND unresolved PDF_DOCLING counted delivered; upper = the reverse. Point estimates only: no assumption about the unresolved judgments is made, so any resolution of them gives a point estimate in [lower, upper].",
            "common_unresolved_as_*": "Scenario-specific sensitivity analyses (same status for both representations); NOT bounds on the contrast.",
            "bootstrap_95": "Percentile cluster bootstrap over 24 base questions, 10,000 resamples, seed 20261201, equal question weights, applied within each scenario; it measures sampling variability conditional on that scenario's imputation.",
            "imprecision_adjusted_union": "[lower CI limit of the lower-bound scenario, upper CI limit of the upper-bound scenario]: a conservative envelope combining identification uncertainty and sampling variability; not a formal Imbens-Manski interval.",
        },
        "primary_complete_case": summary["primary_complete_case"],
        "partial_identification_bounds": {
            "lower": lo["mean_jats_minus_pdf"],
            "upper": hi["mean_jats_minus_pdf"],
            "lower_pp": 100 * lo["mean_jats_minus_pdf"],
            "upper_pp": 100 * hi["mean_jats_minus_pdf"],
            "pairs": 720,
            "base_questions": 24,
        },
        "scenario_bootstrap": {k: summary[k] for k in SCENARIOS},
        "imprecision_adjusted_union": [lo["bootstrap_95"][0], hi["bootstrap_95"][1]],
        "independent_verification": ind,
        "correctness_paired_primary": correct,
        "unresolved_evidence_counts": {
            c: sum(
                r["stage_b_status"] == "unresolved" for r in rewrites(rows) if r["condition"] == c
            )
            for c in REPS
        },
        "pairs_dropped_in_complete_case": 720
        - summary["primary_complete_case"]["paired_evaluable_rewrites"],
        "pairs_dropped_per_question": {
            "min": min(paired_dropped),
            "max": max(paired_dropped),
            "questions_with_any": sum(d > 0 for d in paired_dropped),
        },
        "evidence_missingness": miss,
        "evidence_pattern_over_all_planned_rewrites_per_representation": {
            c: dict(v) for c, v in cats.items()
        },
        "correctness_pattern_over_all_planned_rewrites_per_representation": {
            c: dict(v) for c, v in ccat.items()
        },
        "reformulation_integration_stability_patterns_for_reconciliation": reform["patterns"],
        "interpretation_note": "Stability among evaluable rewrites says nothing about the unresolved ones: a question whose evaluable rewrites are all delivered but which has unresolved rewrites ('..._with_unresolved') is not shown to be stable.",
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }
    reformulation_study.write_new(
        out / "unresolved_bounds_corrected.json", reformulation_study.dump(result)
    )
    reformulation_study.write_new(out / "per_question_evaluability.csv", csv_text(evq))
    if not result["all_checks_pass"]:
        sys.exit("bounds verification failed: " + str([k for k, v in checks.items() if not v]))


# ---- 2. audit ---------------------------------------------------------------------------


class Frame:
    def __init__(self, args):
        self.rows = read(args.reformulation / "final_observations.csv")
        lines = args.items.read_text(encoding="utf-8").splitlines()
        self.raw_items = {json.loads(x)["item_id"]: json.loads(x) for x in lines}
        self.items = {i.item_id: i for i in (BenchmarkItem.model_validate_json(x) for x in lines)}
        package = json.loads(args.contexts.read_bytes())
        self.wording = {(r["ext_id"], r["condition"]): r["question"] for r in package["records"]}
        self.results = {}
        for p in args.results.glob("*.json"):
            v = json.loads(p.read_bytes())
            self.results[v["ext_id"], v["condition"]] = v

    def info(self, r: dict) -> dict:
        res = self.results[r["ext_id"], r["condition"]]
        item = self.items[r["item_id"]]
        raw = res["raw"]
        answer = res["answer"]
        verdict = (
            score_answer(item.gold, answer, "v2")
            if answer is not None and not res["abstained"] and res["parse_status"] != "unparseable"
            else None
        )
        try:
            parsed = json.loads(raw.strip())
            exact = (
                isinstance(parsed, dict)
                and set(parsed) <= {"answer", "abstained"}
                and parsed.get("answer") == answer
            )
        except (ValueError, AttributeError):
            parsed, exact = None, False
        return {
            "result": res,
            "item": item,
            "verdict": verdict,
            "raw": raw,
            "answer": answer,
            "raw_equals_parsed": bool(exact),
            "question": self.wording[r["ext_id"], r["condition"]],
            "member_id": "m_" + sha(f"{r['ext_id']}|{r['condition']}")[:12],
        }


def clean_abstention(i: dict) -> bool:
    """Whole output is exactly a JSON object with answer null/empty and abstained true, nothing else."""
    res = i["result"]
    try:
        obj = json.loads(i["raw"].strip())
    except ValueError:
        return False
    return (
        res["abstained"] is True
        and res["parse_status"] == "parsed"
        and isinstance(obj, dict)
        and set(obj) <= {"answer", "abstained"}
        and obj.get("abstained") is True
        and obj.get("answer") in (None, [], "")
        and i["answer"] in (None, [], "")
    )


def packet_row(
    pid,
    tier,
    priority,
    members,
    rawitem,
    item,
    reason,
    interpreted,
    normalized,
    contract_reason,
    extra=None,
):
    distinct_q = sorted({m["question"] for m in members})
    distinct_a = sorted({json.dumps(m["answer"], ensure_ascii=False) for m in members})
    distinct_raw = sorted({m["raw"] for m in members})
    row = {
        "packet_id": pid,
        "tier": tier,
        "review_priority": priority,
        "n_observations": len(members),
        "n_distinct_wordings": len(distinct_q),
        "n_distinct_generated_answers": len(distinct_a),
        "answer_class": item.answer_class,
        "item_id": item.item_id,
        "frozen_gold_and_mse": review_packets.reference(rawitem),
        "scorer_reason": reason,
        "scoring_contract": CONTRACT[contract_reason],
        "interpreted_answer": json.dumps(list(interpreted), ensure_ascii=False),
        "normalized_answer": json.dumps(normalized, ensure_ascii=False),
        "exact_question_wordings": json.dumps(distinct_q, ensure_ascii=False),
        "generated_answers_distinct": json.dumps(
            [json.loads(a) for a in distinct_a], ensure_ascii=False
        ),
        "raw_responses_distinct": json.dumps(distinct_raw, ensure_ascii=False),
        "raw_differs_from_parsed": any(not m["raw_equals_parsed"] for m in members),
    }
    row.update(extra or {})
    return row


def run_audit(args) -> None:
    out = args.out / "audit"
    f = Frame(args)
    det_inc = [
        r
        for r in f.rows
        if r["stage_c_status"] == "incorrect" and r["stage_c_basis"] == "deterministic"
    ]
    det_cor = [
        r
        for r in f.rows
        if r["stage_c_status"] == "correct" and r["stage_c_basis"] == "deterministic"
    ]
    reason_counts = Counter(r["stage_c_reason"] for r in det_inc)
    expected = {
        "abstained": 139,
        "answer_shape_mismatch": 116,
        "unparseable": 34,
        "value_mismatch": 55,
        "no_numeric_value": 27,
        "entity_not_approved": 4,
    }
    if dict(reason_counts) != expected or len(det_cor) != 760:
        sys.exit(
            f"frame differs from reformulation integration report: {dict(reason_counts)} / {len(det_cor)}"
        )

    # ---- correct-sample protocol and sample FIRST, before any packet content is built -------
    det_correct = det_cor
    frame_lines = sorted(f"{r['ext_id']}|{r['condition']}" for r in det_correct)
    classes = Counter(r["answer_class"] for r in det_correct)
    alloc = {
        c: max(CORRECT_AUDIT_MIN_PER_CLASS, round(CORRECT_AUDIT_SIZE * n / len(det_correct)))
        for c, n in classes.items()
    }
    alloc = {c: min(k, classes[c]) for c, k in alloc.items()}
    while sum(alloc.values()) > CORRECT_AUDIT_SIZE:  # trim the largest allocation
        big = max(alloc, key=lambda c: (alloc[c], c))
        alloc[big] -= 1
    while sum(alloc.values()) < CORRECT_AUDIT_SIZE:
        big = max(classes, key=lambda c: (classes[c] - alloc[c], c))
        alloc[big] += 1
    ranked = sorted(
        det_correct,
        key=lambda r: sha(
            f"{CORRECT_AUDIT_SEED}:{L.SENSITIVITY}-correct-audit:{r['ext_id']}|{r['condition']}"
        ),
    )
    sample = []
    for c in sorted(alloc):
        sample += [r for r in ranked if r["answer_class"] == c][: alloc[c]]
    protocol = {
        "purpose": "outcome-independent check for false-positive deterministic scoring",
        "documented_before_content_review": "Protocol and sample are produced by this command before the packets are rendered; no sampled content was inspected by the analyst.",
        "sampling_frame": f"all observations with stage_c_status=correct and stage_c_basis=deterministic in {L.REFORMULATION}/final_observations.csv (originals and rewrites, both representations)",
        "frame_size": len(det_correct),
        "frame_sha256_of_sorted_ext_id_condition_lines": sha("\n".join(frame_lines)),
        "frame_by_answer_class": dict(sorted(classes.items())),
        "seed": CORRECT_AUDIT_SEED,
        "size": CORRECT_AUDIT_SIZE,
        "allocation_rule": f"proportional to class share, minimum {CORRECT_AUDIT_MIN_PER_CLASS} per class (capped at class size), adjusted to total {CORRECT_AUDIT_SIZE}",
        "allocation": dict(sorted(alloc.items())),
        "within_class_order": "ascending sha256(f'{seed}:pass11-correct-audit:{ext_id}|{condition}')",
        "sampled_observation_key_sha256": sha(
            "\n".join(sorted(f"{r['ext_id']}|{r['condition']}" for r in sample))
        ),
        "selection_uses": "answer class and identifiers only; not representation, variant, Stage B status, wording or answer text",
    }
    reformulation_study.write_new(
        out / "correct_audit_sampling_protocol.json", reformulation_study.dump(protocol)
    )

    # ---- incorrect: info per observation, consistency with the recorded frozen reason -------
    infos = {(r["ext_id"], r["condition"]): f.info(r) for r in det_inc}
    problems = []
    for r in det_inc:
        i = infos[r["ext_id"], r["condition"]]
        reason = r["stage_c_reason"]
        if reason in ("abstained", "unparseable"):
            ok = (i["result"]["parse_status"] == "unparseable") == (reason == "unparseable") and (
                reason == "unparseable" or bool(i["result"]["abstained"])
            )
        else:
            ok = (
                i["verdict"] is not None
                and i["verdict"].status == "incorrect"
                and i["verdict"].reason == reason
            )
        if not ok:
            problems.append((r["ext_id"], r["condition"], reason))
    if problems:
        sys.exit(f"rescoring disagrees with recorded reasons: {problems[:5]}")

    groups: dict = defaultdict(list)
    meta: dict = {}
    for r in det_inc:
        i = infos[r["ext_id"], r["condition"]]
        item, reason = i["item"], r["stage_c_reason"]
        if reason == "abstained":
            tier = "A1" if clean_abstention(i) else "A2"
            key = f"{tier}|{item.item_id}" + ("" if tier == "A1" else f"|{i['raw']}")
            interpreted, normalized = (), None
        elif reason == "unparseable":
            tier = "U"
            key = f"U|{item.item_id}|{i['raw']}"
            interpreted, normalized = (), None
        else:
            tier = "S" if reason == "answer_shape_mismatch" else "V"
            key = reformulation_study.adjudication_group(
                item, reason, i["verdict"].interpreted, i["answer"]
            )  # frozen group key
            interpreted = i["verdict"].interpreted
            normalized = normalized_answer(i["answer"], item.answer_class)
        gk = (tier, key)
        groups[gk].append({**i, "row": r})
        meta[gk] = (reason, interpreted, normalized)
    priority = {"S": 1, "V": 2, "U": 3, "A2": 4, "A1": 5}
    packets, members, key_rows = [], [], []
    for (tier, key), ms in sorted(
        groups.items(), key=lambda kv: (priority[kv[0][0]], sha(kv[0][1]))
    ):
        reason, interpreted, normalized = meta[(tier, key)]
        pid = f"{tier}-{sha(key)[:8]}"
        item = ms[0]["item"]
        packets.append(
            packet_row(
                pid,
                tier,
                priority[tier],
                ms,
                f.raw_items[item.item_id],
                item,
                reason,
                interpreted,
                normalized,
                reason,
            )
        )
        for m in sorted(ms, key=lambda x: x["member_id"]):
            members.append(
                {
                    "packet_id": pid,
                    "member_id": m["member_id"],
                    "tier": tier,
                    "item_id": item.item_id,
                    "exact_question_wording": m["question"],
                    "generated_answer": json.dumps(m["answer"], ensure_ascii=False),
                    "raw_response": m["raw"],
                    "raw_equals_parsed": m["raw_equals_parsed"],
                }
            )
            r = m["row"]
            key_rows.append(
                {
                    "packet_id": pid,
                    "member_id": m["member_id"],
                    "ext_id": r["ext_id"],
                    "condition": r["condition"],
                    "variant": r["variant"],
                    "stage_b_status": r["stage_b_status"],
                    "stop_reason": m["result"]["stop_reason"],
                }
            )
    if len({p["packet_id"] for p in packets}) != len(packets):
        sys.exit("packet id collision")

    # ---- abstention verification ------------------------------------------------------------
    ab_all = [
        infos[(r["ext_id"], r["condition"])] for r in det_inc if r["stage_c_reason"] == "abstained"
    ]
    all_abstained_results = [v for v in f.results.values() if v["abstained"]]
    ab_check = {
        "abstained_observations": len(ab_all),
        "clean_abstentions_tier_A1": sum(clean_abstention(i) for i in ab_all),
        "abstentions_with_any_other_content_tier_A2": sum(not clean_abstention(i) for i in ab_all),
        "distinct_raw_outputs_among_abstentions": sorted({i["raw"] for i in ab_all}),
        "all_results_with_abstained_true_in_production_run": len(all_abstained_results),
        "all_abstained_true_results_are_in_frame": len(all_abstained_results) == len(ab_all),
        "conclusion": "All abstentions are bare JSON objects with a null answer; the parser discarded no answer text."
        if all(clean_abstention(i) for i in ab_all)
        else "SOME ABSTENTIONS CARRY OTHER CONTENT: see tier A2 packets.",
    }

    # ---- correct-sample packets --------------------------------------------------------------
    cpk, cmem, ckey = [], [], []
    for r in sorted(
        sample, key=lambda r: sha(f"{CORRECT_AUDIT_SEED}:order:{r['ext_id']}|{r['condition']}")
    ):
        i = f.info(r)
        item = i["item"]
        v = score_answer(item.gold, i["answer"], "v2")
        assert v.status == "correct"
        pid = "K-" + sha(f"correct|{r['ext_id']}|{r['condition']}")[:8]
        row = packet_row(
            pid,
            "K",
            6,
            [i],
            f.raw_items[item.item_id],
            item,
            "(none: scored correct)",
            v.interpreted,
            normalized_answer(i["answer"], item.answer_class),
            "correct",
            {"scorer_detail": v.detail},
        )
        row["scorer_verdict"] = "correct"
        cpk.append(row)
        cmem.append(
            {
                "packet_id": pid,
                "member_id": i["member_id"],
                "tier": "K",
                "item_id": item.item_id,
                "exact_question_wording": i["question"],
                "generated_answer": json.dumps(i["answer"], ensure_ascii=False),
                "raw_response": i["raw"],
                "raw_equals_parsed": i["raw_equals_parsed"],
            }
        )
        ckey.append(
            {
                "packet_id": pid,
                "member_id": i["member_id"],
                "ext_id": r["ext_id"],
                "condition": r["condition"],
                "variant": r["variant"],
                "stage_b_status": r["stage_b_status"],
            }
        )

    template_fields = [
        "packet_id",
        "tier",
        "n_observations",
        "researcher_classification",
        "member_overrides",
        "notes",
        "reviewer",
        "decided_utc",
    ]
    templ = lambda ps: [
        {
            "packet_id": p["packet_id"],
            "tier": p["tier"],
            "n_observations": p["n_observations"],
            "researcher_classification": "",
            "member_overrides": "",
            "notes": "",
            "reviewer": "",
            "decided_utc": "",
        }
        for p in ps
    ]
    reformulation_study.write_new(out / "audit_packets_incorrect.csv", csv_text(packets))
    reformulation_study.write_new(out / "audit_members_incorrect.csv", csv_text(members))
    reformulation_study.write_new(
        out / "audit_decision_template_incorrect.csv", csv_text(templ(packets), template_fields)
    )
    reformulation_study.write_new(
        out / "audit_key_unmasked_incorrect_DO_NOT_OPEN_BEFORE_DECISIONS.csv", csv_text(key_rows)
    )
    reformulation_study.write_new(out / "correct_audit_packets.csv", csv_text(cpk))
    reformulation_study.write_new(out / "correct_audit_members.csv", csv_text(cmem))
    reformulation_study.write_new(
        out / "correct_audit_decision_template.csv", csv_text(templ(cpk), template_fields)
    )
    reformulation_study.write_new(
        out / "correct_audit_key_unmasked_DO_NOT_OPEN_BEFORE_DECISIONS.csv", csv_text(ckey)
    )
    reformulation_study.write_new(
        out / "audit_packets_incorrect.md",
        render_md(packets, members, "Stage C scorer audit: deterministic incorrect observations"),
    )
    reformulation_study.write_new(
        out / "correct_audit_packets.md",
        render_md(
            cpk, cmem, "Stage C scorer audit: seeded sample of deterministic correct observations"
        ),
    )
    by_tier = {}
    for t in ("S", "V", "U", "A2", "A1"):
        ps = [p for p in packets if p["tier"] == t]
        by_tier[t] = {
            "packets": len(ps),
            "observations": sum(p["n_observations"] for p in ps),
            "by_reason": {
                k: sum(p["n_observations"] for p in ps if p["scorer_reason"] == k)
                for k in sorted({p["scorer_reason"] for p in ps})
            },
        }
    wl = {
        "observations_before_grouping": len(det_inc),
        "observations_by_reason": dict(reason_counts),
        "packets_after_grouping": len(packets),
        "by_tier": by_tier,
        "tier_legend": {
            "S": "answer_shape_mismatch (priority 1)",
            "V": "value_mismatch / no_numeric_value / entity_not_approved (2)",
            "U": "unparseable (3, raw preserved)",
            "A2": "abstention with any content beyond a bare null answer (4)",
            "A1": "clean abstention (5, per-item, complete inventory in members file)",
        },
        "priority_review_packets_S_V_U_A2": sum(p["tier"] != "A1" for p in packets),
        "priority_review_observations": sum(
            p["n_observations"] for p in packets if p["tier"] != "A1"
        ),
        "grouping_rule": "S/V: the frozen adjudication key (item, item digest, rules v2, scorer reason, interpreted reading, normalized answer). U: identical item and raw output. A1/A2: item (+raw for A2). Wordings and generated surface forms within a group are all listed; no group merges different items, reasons or normalized answers.",
        "max_group_size": max(p["n_observations"] for p in packets),
        "groups_with_more_than_one_distinct_generated_surface_form": sum(
            p["n_distinct_generated_answers"] > 1 for p in packets
        ),
        "packets_where_raw_differs_from_parsed": sum(
            bool(p["raw_differs_from_parsed"]) for p in packets
        ),
        "membership_counts_per_packet": {p["packet_id"]: p["n_observations"] for p in packets},
        "member_rows_equal_observations": len(members) == len(det_inc)
        and sum(p["n_observations"] for p in packets) == len(det_inc),
        "abstention_verification": ab_check,
        "correct_audit": {"frame": len(det_correct), "sample": len(cpk)},
        "decision_vocabulary_suggested": CLASSES,
    }
    reformulation_study.write_new(out / "audit_workload_summary.json", reformulation_study.dump(wl))
    reformulation_study.write_new(out / "README.md", README_AUDIT)


README_AUDIT = """# reformulation sensitivity Stage C scorer audit packets

Purpose: separate genuine scientific errors from answer-format and scorer limitations among the 375 frozen
deterministic-incorrect observations, and estimate possible false-positive scoring with a seeded sample of
deterministic-correct observations. **No semantic judgment has been made by the analyst.** The frozen scoring
rules, labels and primary results are unchanged; any decision made from these packets is a secondary,
exploratory analysis and never replaces the frozen primary scoring.

Files
- `audit_packets_incorrect.md|csv` one packet per group (priority S, V, U, A2 first; A1 clean abstentions last).
- `audit_members_incorrect.csv` every observation (exact wording, generated answer, raw response), 375 rows.
- `audit_decision_template_incorrect.csv` blank decisions, one per packet; `member_overrides` lets you split a group
  (`member_id=classification;...`) without collapsing different meanings.
- `correct_audit_*` the same four files for the sample of deterministic-correct observations; protocol in
  `correct_audit_sampling_protocol.json`.
- `*_key_unmasked_DO_NOT_OPEN_BEFORE_DECISIONS.csv` representation, original/rewrite status and Stage B outcome per
  member. Packets themselves contain none of these. Open the keys only after decisions are saved.

Suggested `researcher_classification` values (free to replace): scientific_error, format_or_scorer_limitation,
substantively_acceptable_answer, ambiguous_or_cannot_decide, needs_discussion.
Packet ids are stable: tier letter plus the first 8 hex digits of the sha256 of the group key.
"""


def render_md(packets, members, title) -> str:
    by = defaultdict(list)
    for m in members:
        by[m["packet_id"]].append(m)
    lines = [
        f"# {title}",
        "",
        f"{len(packets)} packets; {sum(p['n_observations'] for p in packets)} observations. Representation, arm and Stage B outcome are masked.",
        "",
    ]
    for p in packets:
        lines += [
            f"## {p['packet_id']}  (tier {p['tier']}, {p['n_observations']} observation(s), {p['n_distinct_wordings']} wording(s))",
            "",
            f"- answer class: {p['answer_class']}; item: {p['item_id']}",
            f"- frozen gold and MSE: {p['frozen_gold_and_mse']}",
            f"- scorer reason: `{p['scorer_reason']}`"
            + (f" ({p['scorer_detail']})" if p.get("scorer_detail") else ""),
            f"- scoring contract: {p['scoring_contract']}",
            f"- interpreted answer: {p['interpreted_answer']}; normalized answer: {p['normalized_answer']}",
            f"- raw output differs from parsed answer for some member: {p['raw_differs_from_parsed']}",
            "",
            "| member | exact question wording | generated answer | raw response |",
            "|---|---|---|---|",
        ]
        for m in by[p["packet_id"]]:
            esc = lambda s: str(s).replace("|", "\\|").replace("\n", " ")
            lines.append(
                f"| {m['member_id']} | {esc(m['exact_question_wording'])} | {esc(m['generated_answer'])} | {esc(m['raw_response'])} |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


# ---- 3. descriptive -----------------------------------------------------------------------


def cluster_rate_ci(rows, condition, resamples=10_000):
    """P(correct | delivered), P(correct | not delivered) and their difference, cluster bootstrap over questions."""
    sel = [
        r
        for r in rewrites(rows)
        if (condition == "both" or r["condition"] == condition)
        and r["stage_b_status"] in ("delivered", "not_delivered")
        and r["stage_c_status"] in ("correct", "incorrect")
    ]
    by = defaultdict(list)
    for r in sel:
        by[r["item_id"]].append(r)
    qs = sorted(by)
    rng = random.Random(SEED)
    d_, n_, df = [], [], []
    for _ in range(resamples):
        pick = [r for q in rng.choices(qs, k=len(qs)) for r in by[q]]
        a = [r["stage_c_status"] == "correct" for r in pick if r["stage_b_status"] == "delivered"]
        b = [
            r["stage_c_status"] == "correct" for r in pick if r["stage_b_status"] == "not_delivered"
        ]
        if a:
            d_.append(sum(a) / len(a))
        if b:
            n_.append(sum(b) / len(b))
        if a and b:
            df.append(sum(a) / len(a) - sum(b) / len(b))
    pct = lambda v: (
        None
        if len(v) < 100
        else [sorted(v)[int(0.025 * len(v))], sorted(v)[int(0.975 * len(v)) - 1]]
    )
    cnt = Counter((r["stage_b_status"], r["stage_c_status"]) for r in sel)
    dn, nn = (
        cnt["delivered", "correct"] + cnt["delivered", "incorrect"],
        cnt["not_delivered", "correct"] + cnt["not_delivered", "incorrect"],
    )
    return {
        "delivered": {
            "correct": cnt["delivered", "correct"],
            "n": dn,
            "rate": cnt["delivered", "correct"] / dn,
            "ci95": pct(d_),
            "draws": len(d_),
        },
        "not_delivered": {
            "correct": cnt["not_delivered", "correct"],
            "n": nn,
            "rate": cnt["not_delivered", "correct"] / nn,
            "ci95": pct(n_),
            "draws": len(n_),
        },
        "difference": {
            "value": cnt["delivered", "correct"] / dn - cnt["not_delivered", "correct"] / nn,
            "ci95": pct(df),
            "draws": len(df),
        },
        "questions": len(qs),
        "excluded_unresolved_evidence": sum(
            1
            for r in rewrites(rows)
            if (condition == "both" or r["condition"] == condition)
            and r["stage_b_status"] == "unresolved"
        ),
    }


def run_descriptive(args) -> None:
    out = args.out / "descriptive"
    rows = read(args.reformulation / "final_observations.csv")
    reform = json.loads((args.reformulation / "statistical_summary_n30.json").read_bytes())
    evq = per_question_evaluability(rows)
    f = Frame(args)
    res = {
        "label": "reformulation sensitivity descriptive summaries (exploratory; no causal or mechanistic claims). Originals are reported separately from rewrites."
    }

    # stable evidence, variable correctness (representation-specific, all 30 planned rewrites; also reformulation integration paired patterns)
    stable_var = {}
    for c in REPS:
        lst = []
        for r in evq:
            d, n, u = (
                r[f"{c}_evidence_delivered"],
                r[f"{c}_evidence_not_delivered"],
                r[f"{c}_evidence_unresolved"],
            )
            mixed_correct = r[f"{c}_correct"] > 0 and r[f"{c}_incorrect"] > 0
            if (d == 0 or n == 0) and (d + n) > 0 and mixed_correct:
                lst.append(
                    {
                        "item_id": r["item_id"],
                        "paper_id": r["paper_id"],
                        "answer_class": r["answer_class"],
                        "evidence": f"{d} delivered / {n} not / {u} unresolved",
                        "correct": r[f"{c}_correct"],
                        "incorrect": r[f"{c}_incorrect"],
                        "evidence_unresolved": u,
                        "reformulation_integration_paired_evidence_pattern": reform["per_question"][
                            r["item_id"]
                        ]["evidence"][c]["pattern"],
                    }
                )
        stable_var[c] = {
            "definition": "evidence single-valued among evaluable rewrites (>=1 evaluable) and correctness mixed over the planned 30 rewrites",
            "n_questions": len(lst),
            "of_which_with_unresolved_evidence": sum(x["evidence_unresolved"] > 0 for x in lst),
            "questions": lst,
        }
    res["stable_evidence_variable_correctness"] = stable_var

    # original vs rewrites
    res["original_vs_rewrites"] = {}
    for c in REPS:
        oc_rw_inc, oi_rw_cor = [], []
        for r in evq:
            o = r[f"{c}_original_correct"]
            k, i_ = r[f"{c}_correct"], r[f"{c}_incorrect"]
            rec = {
                "item_id": r["item_id"],
                "paper_id": r["paper_id"],
                "answer_class": r["answer_class"],
                "rewrites_correct": k,
                "rewrites_incorrect": i_,
                "rewrites_evaluable": k + i_,
            }
            if o == "correct" and i_ > 0:
                oc_rw_inc.append(rec)
            if o == "incorrect" and k > 0:
                oi_rw_cor.append(rec)
        res["original_vs_rewrites"][c] = {
            "original_correct_but_some_rewrites_incorrect": {
                "n_questions": len(oc_rw_inc),
                "n_original_correct": sum(r[f"{c}_original_correct"] == "correct" for r in evq),
                "questions": oc_rw_inc,
            },
            "original_incorrect_but_some_rewrites_correct": {
                "n_questions": len(oi_rw_cor),
                "n_original_incorrect": sum(r[f"{c}_original_correct"] == "incorrect" for r in evq),
                "questions": oi_rw_cor,
            },
        }

    # distribution of per-question rates (rewrites only)
    dist = {}
    bins = [(0, 0), (0.0001, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 0.9999), (1, 1)]
    for o, kc, ki in (("correct", "correct", "incorrect"),):
        for c in REPS:
            rates = [
                r[f"{c}_{kc}"] / (r[f"{c}_{kc}"] + r[f"{c}_{ki}"])
                for r in evq
                if r[f"{c}_{kc}"] + r[f"{c}_{ki}"]
            ]
            q = statistics.quantiles(rates, n=4, method="inclusive")
            dist[f"{o}|{c}"] = {
                "n_questions": len(rates),
                "mean": statistics.fmean(rates),
                "median": statistics.median(rates),
                "quartiles_inclusive": q,
                "min": min(rates),
                "max": max(rates),
                "exactly_0": sum(x == 0 for x in rates),
                "exactly_1": sum(x == 1 for x in rates),
                "bins": {f"({lo},{hi}]": sum(lo <= x <= hi for x in rates) for lo, hi in bins},
                "rates_by_question": {
                    r["item_id"]: x
                    for r, x in zip(
                        [r for r in evq if r[f"{c}_{kc}"] + r[f"{c}_{ki}"]], rates, strict=True
                    )
                },
            }
    res["per_question_correctness_rate_distribution_rewrites"] = dist

    # failure-type counts by representation and variant
    fail = {}
    for variant in ("rewrite", "original"):
        for c in REPS:
            sel = [r for r in rows if r["variant"] == variant and r["condition"] == c]
            reasons = Counter(
                (
                    r["stage_c_basis"] if r["stage_c_status"] != "correct" else "",
                    r["stage_c_reason"],
                )
                for r in sel
                if r["stage_c_status"] == "incorrect"
            )
            stop = Counter(
                f.results[r["ext_id"], r["condition"]]["stop_reason"]
                for r in sel
                if r["stage_c_reason"] == "unparseable"
            )
            fail[f"{variant}|{c}"] = {
                "observations": len(sel),
                "correct": sum(r["stage_c_status"] == "correct" for r in sel),
                "incorrect": sum(r["stage_c_status"] == "incorrect" for r in sel),
                "deterministic_incorrect_by_reason": {
                    k[1]: v for k, v in reasons.items() if k[0] == "deterministic"
                },
                "adjudicated_incorrect": sum(
                    v for k, v in reasons.items() if k[0] != "deterministic"
                ),
                "abstained": reasons[("deterministic", "abstained")],
                "answer_format_failures_unparseable_or_shape": reasons[
                    ("deterministic", "unparseable")
                ]
                + reasons[("deterministic", "answer_shape_mismatch")],
                "unparseable_stop_reasons": dict(stop),
            }
    res["abstention_and_format_failures"] = fail

    # overlap distributions across questions
    pq = reform["per_question"]
    ov = {}
    for c in REPS:
        for kind in ("candidate", "included"):
            v = [q["overlap"][c][kind] for q in pq.values() if q["overlap"][c][kind] is not None]
            ov[f"{c}|{kind}"] = {
                "n_questions": len(v),
                "mean": statistics.fmean(v),
                "median": statistics.median(v),
                "min": min(v),
                "max": max(v),
            }
    res["retrieval_and_context_overlap_between_rewrites"] = {
        "per_question_distribution": ov,
        "reformulation_integration_means_with_cluster_ci": reform[
            "within_representation_chunk_overlap"
        ],
        "reformulation_integration_rewrite_vs_original": reform["overlap_with_original"],
    }

    # missingness
    miss = {}
    for c in REPS:
        u = {r["item_id"]: r[f"{c}_evidence_unresolved"] for r in evq}
        miss[c] = {
            "unresolved_by_question": u,
            "questions_with_unresolved": sum(v > 0 for v in u.values()),
            "top_questions": sorted(u.items(), key=lambda kv: (-kv[1], kv[0]))[:5],
        }
    res["evidence_missingness_by_question"] = {
        "source": "bounds/per_question_evaluability.csv (all columns by question and representation)",
        **miss,
    }
    reformulation_study.write_new(out / "descriptive_summary.json", reformulation_study.dump(res))

    assoc = {
        "label": "Descriptive association; P(correct|evidence status) among rewrites with both outcomes evaluable; cluster bootstrap over base questions (10,000, seed 20261201); not causal",
        "scopes": {c: cluster_rate_ci(rows, c) for c in ("both", *REPS)},
    }
    d = assoc["scopes"]["both"]["difference"]
    p = reform["evidence_by_correctness_descriptive"]["rewrite|both"]
    assoc["matches_reformulation_integration"] = (
        abs(d["value"] - p["difference"]) < 1e-12
        and d["ci95"] == p["cluster_bootstrap_95_over_questions"]
    )
    reformulation_study.write_new(out / "association_with_ci.json", reformulation_study.dump(assoc))
    if not assoc["matches_reformulation_integration"]:
        sys.exit("association difference/CI disagrees with reformulation integration")


def main(argv=None) -> None:
    data = L.EXTENSION_DATA
    rd = L.ORIGINAL_DATA
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("command", choices=("bounds", "audit", "descriptive"))
    p.add_argument("--reformulation", type=Path, default=data / f"{L.REFORMULATION}")
    p.add_argument("--out", type=Path, default=data / f"{L.SENSITIVITY}")
    p.add_argument("--items", type=Path, default=rd / "benchmark/releases/benchmark_v1/items.jsonl")
    p.add_argument("--results", type=Path, default=data / "production_results/prod_out/run/results")
    p.add_argument("--contexts", type=Path, default=data / "production/contexts_production.json")
    args = p.parse_args(argv)
    {"bounds": run_bounds, "audit": run_audit, "descriptive": run_descriptive}[args.command](args)


if __name__ == "__main__":
    main()
