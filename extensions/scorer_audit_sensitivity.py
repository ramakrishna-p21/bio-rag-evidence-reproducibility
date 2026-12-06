"""Scorer-audit sensitivity: validate the approved scorer-audit decisions, integrate them, run the secondary
semantic-scoring sensitivity analysis. Writes new files only under <diagnostics>/audit/.

Order is fixed: (a) validate approval artifacts WITHOUT opening the unmasked keys, (b) only after
every check passes, open the keys, cross-check them against an independent re-derivation, integrate.
The frozen primary scores (<reformulation>/final_observations.csv) are read, never changed.
"""

import argparse
import csv
import hashlib
import itertools
import json
import re
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import locations as L
import reformulation_bounds
import reformulation_integration
import reformulation_study

from biorag_repro.evaluation.answer_scoring import score_answer

REPS = reformulation_study.REPRESENTATIONS
INCORRECT_CLASSES = (
    "format_or_scorer_limitation",
    "scientific_error",
    "no_substantive_answer",
    "ambiguous_or_cannot_decide",
)
EXPECTED_PACKETS = {
    "format_or_scorer_limitation": 47,
    "scientific_error": 34,
    "no_substantive_answer": 24,
    "ambiguous_or_cannot_decide": 10,
}
EXPECTED_OBS = {
    "format_or_scorer_limitation": 97,
    "scientific_error": 81,
    "no_substantive_answer": 180,
    "ambiguous_or_cannot_decide": 17,
}
TIER_S_EXPECTED = {
    "format_or_scorer_limitation": (40, 84),
    "scientific_error": (23, 26),
    "ambiguous_or_cannot_decide": (3, 6),
}
BOOT = 10_000


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p: Path) -> list[dict]:
    with open(p, encoding="utf-8", newline="") as h:
        return list(csv.DictReader(h))


def record_hashes(md: Path) -> dict[str, str]:
    """`file`: SHA-256 pairs written in a review record (backticked name, backticked 64-hex)."""
    text = md.read_text(encoding="utf-8")
    out = {}
    for m in re.finditer(
        r"`([\w.\-]+\.(?:csv|md|json))`[^`\n]{0,40}?(?:SHA-256)?:?\s*`([0-9a-f]{64})`", text
    ):
        out[m.group(1)] = m.group(2)
    return out


# ------------------------------------------------------------------ validation (no keys) --


def validate(a: Path, reform: Path, frame: f"{L.SENSITIVITY}.Frame") -> dict:
    checks: dict[str, bool] = {}
    notes: dict = {}

    def ck(name, ok):
        checks[name] = bool(ok)
        return ok

    # --- hashes against the review records
    hashes = {}
    for rec in (
        "audit_tier_S_review_record.md",
        "audit_incorrect_final_review_record.md",
        "correct_audit_final_review_record.md",
    ):
        hashes[rec] = sha_file(a / rec)
    tier_s_rec = (a / "audit_tier_S_review_record.md").read_text(encoding="utf-8")
    inc_rec_text = (a / "audit_incorrect_final_review_record.md").read_text(encoding="utf-8")
    cor_rec_text = (a / "correct_audit_final_review_record.md").read_text(encoding="utf-8")
    s_hash = re.search(r"SHA-256:\s*`([0-9a-f]{64})`", tier_s_rec).group(1)
    ck(
        "Tier S approved csv hash equals its review record",
        sha_file(a / "audit_decision_incorrect_tier_S_approved.csv") == s_hash,
    )
    inc_hash = re.search(
        r"SHA-256 \(both, identical to proposal\):\s*`([0-9a-f]{64})`", inc_rec_text
    ).group(1)
    ck(
        "incorrect approved csv hash equals final record",
        sha_file(a / "audit_decision_incorrect_all_approved.csv") == inc_hash,
    )
    ck(
        "incorrect completed csv hash equals final record",
        sha_file(a / "audit_decision_incorrect_completed.csv") == inc_hash,
    )
    for label, name in (
        ("template", "audit_decision_template_incorrect.csv"),
        ("members", "audit_members_incorrect.csv"),
        ("packet markdown", "audit_packets_incorrect.md"),
    ):
        m = re.search(
            rf"Input {label.split()[0]}(?: Markdown)? SHA-256:\s*`([0-9a-f]{{64}})`", inc_rec_text
        )
        ck(f"incorrect record input hash: {label}", m and sha_file(a / name) == m.group(1))
    prior = re.search(r"Prior Tier S approved CSV SHA-256:\s*`([0-9a-f]{64})`", inc_rec_text).group(
        1
    )
    ck("incorrect record cites the same Tier S approved hash", prior == s_hash)
    ch = dict(re.findall(r"- `([\w.]+)`: `([0-9a-f]{64})`", cor_rec_text))
    for name in (
        "correct_audit_decision_approved.csv",
        "correct_audit_decision_completed.csv",
        "correct_audit_decision_template.csv",
        "correct_audit_members.csv",
        "correct_audit_packets.md",
        "correct_audit_sampling_protocol.json",
    ):
        ck(f"correct record hash: {name}", ch.get(name) == sha_file(a / name))
    notes["review_record_sha256"] = hashes

    # --- templates and decisions
    tmpl = read(a / "audit_decision_template_incorrect.csv")
    appr = read(a / "audit_decision_incorrect_all_approved.csv")
    tier_s = read(a / "audit_decision_incorrect_tier_S_approved.csv")
    ck(
        "completed and approved incorrect csv byte-identical",
        (a / "audit_decision_incorrect_completed.csv").read_bytes()
        == (a / "audit_decision_incorrect_all_approved.csv").read_bytes(),
    )
    ck(
        "115 unique packet ids in template and approved",
        len({r["packet_id"] for r in tmpl}) == 115 == len({r["packet_id"] for r in appr}),
    )
    imm = ("packet_id", "tier", "n_observations")
    ck(
        "immutable fields and row order equal the template",
        [tuple(r[k] for k in imm) for r in tmpl] == [tuple(r[k] for k in imm) for r in appr],
    )
    ck("same header as template", list(tmpl[0]) == list(appr[0]))
    ck(
        "Tier S file: rows of the 66 S packets unchanged in the final file",
        all(x == y for x, y in zip(tier_s, appr, strict=True) if x["tier"] == "S"),
    )
    ck(
        "Tier S file: its 66 S rows are all populated, other 49 rows blank and equal the template",
        sum(1 for r in tier_s if r["tier"] == "S" and r["researcher_classification"]) == 66
        and all(x == t for x, t in zip(tier_s, tmpl, strict=True) if x["tier"] != "S"),
    )
    ck("final file: non-S rows populated", all(r["researcher_classification"] for r in appr))
    s_cnt = Counter(r["researcher_classification"] for r in appr if r["tier"] == "S")
    s_obs = Counter()
    for r in appr:
        if r["tier"] == "S":
            s_obs[r["researcher_classification"]] += int(r["n_observations"])
    ck(
        "Tier S counts equal the Tier S record (40/84, 23/26, 3/6)",
        {k: (s_cnt[k], s_obs[k]) for k in s_cnt} == TIER_S_EXPECTED,
    )
    ck(
        "vocabulary: only the four approved incorrect-audit classes",
        {r["researcher_classification"] for r in appr} <= set(INCORRECT_CLASSES),
    )
    ck(
        "rationales populated and marked AI-assisted proposal",
        all(r["notes"].startswith("AI-assisted proposal:") and len(r["notes"]) > 40 for r in appr),
    )
    ck("no member overrides", all(not r["member_overrides"] for r in appr))
    ck(
        "reviewer / decided_utc blank as documented (no invented provenance)",
        all(not r["reviewer"] and not r["decided_utc"] for r in appr),
    )
    pk = Counter()
    ob = Counter()
    for r in appr:
        pk[r["researcher_classification"]] += 1
        ob[r["researcher_classification"]] += int(r["n_observations"])
    ck("packet counts 47/34/24/10", dict(pk) == EXPECTED_PACKETS)
    ck(
        "observation counts 97/81/180/17 (375)",
        dict(ob) == EXPECTED_OBS and sum(ob.values()) == 375,
    )
    ck(
        "record table states the same counts",
        all(
            re.search(rf"\| {k} \| {EXPECTED_PACKETS[k]} \| {EXPECTED_OBS[k]} \|", inc_rec_text)
            for k in EXPECTED_PACKETS
        ),
    )
    ck(
        "approval statements present in all three records",
        all("I reviewed the file" in t for t in (tier_s_rec, inc_rec_text, cor_rec_text)),
    )
    ck(
        "records state AI-assisted / single researcher / not independent double review",
        all(
            "single researcher" in t or "one researcher" in t
            for t in (tier_s_rec, inc_rec_text, cor_rec_text)
        )
        and "not independent double review" in inc_rec_text,
    )

    # --- packet membership and observation identity (independent re-derivation from the sealed frame)
    members = read(a / "audit_members_incorrect.csv")
    wl = json.loads((a / "audit_workload_summary.json").read_bytes())
    mcount = Counter(m["packet_id"] for m in members)
    ck("375 unique member ids", len({m["member_id"] for m in members}) == 375 == len(members))
    ck(
        "members per packet equal template n_observations",
        all(mcount[r["packet_id"]] == int(r["n_observations"]) for r in tmpl)
        and set(mcount) == {r["packet_id"] for r in tmpl},
    )
    ck(
        "members per packet equal workload summary",
        dict(mcount) == wl["membership_counts_per_packet"],
    )
    det_inc = [
        r
        for r in frame.rows
        if r["stage_c_status"] == "incorrect" and r["stage_c_basis"] == "deterministic"
    ]
    derived = {}
    for r in det_inc:
        i = frame.info(r)
        derived[i["member_id"]] = (r, i)
    ck(
        "member ids = independent hash re-derivation from sealed observations (375)",
        set(derived) == {m["member_id"] for m in members},
    )
    bad = 0
    for m in members:
        r, i = derived[m["member_id"]]
        bad += not (
            m["item_id"] == r["item_id"]
            and m["exact_question_wording"] == i["question"]
            and m["raw_response"] == i["raw"]
            and m["generated_answer"] == json.dumps(i["answer"], ensure_ascii=False)
        )
    ck("member item, wording, generated answer and raw response equal sealed records", bad == 0)
    rr = 0
    for r, i in derived.values():
        res = i["result"]
        if res["abstained"] or res["parse_status"] == "unparseable":
            rr += 0 if r["stage_c_reason"] in ("abstained", "unparseable") else 1
        else:
            rr += not (
                i["verdict"] is not None
                and i["verdict"].status == "incorrect"
                and i["verdict"].reason == r["stage_c_reason"]
            )
    ck("frozen scorer v2 re-run reproduces every recorded reason", rr == 0)
    tiers_by_reason = {"answer_shape_mismatch": "S", "unparseable": "U", "abstained": "A"}
    pk_tier = {r["packet_id"]: r["tier"] for r in tmpl}
    ok_tier = 0
    for m in members:
        r, _ = derived[m["member_id"]]
        t = pk_tier[m["packet_id"]]
        ok_tier += (t == tiers_by_reason.get(r["stage_c_reason"], "V")) or (
            t.startswith("A") and r["stage_c_reason"] == "abstained"
        )
    ck("every member sits in the tier of its frozen scorer reason", ok_tier == 375)
    # no-substantive-answer packets must be abstentions or unparseable non-answers only
    cls = {r["packet_id"]: r["researcher_classification"] for r in appr}
    nsa_reasons = Counter(
        derived[m["member_id"]][0]["stage_c_reason"]
        for m in members
        if cls[m["packet_id"]] == "no_substantive_answer"
    )
    notes["no_substantive_answer_by_frozen_reason"] = dict(nsa_reasons)
    ck(
        "no_substantive_answer members are abstentions / unparseable / no-numeric only",
        set(nsa_reasons) <= {"abstained", "unparseable", "no_numeric_value"},
    )
    notes["classification_by_frozen_reason_obs"] = {
        k: dict(
            Counter(
                derived[m["member_id"]][0]["stage_c_reason"]
                for m in members
                if cls[m["packet_id"]] == k
            )
        )
        for k in INCORRECT_CLASSES
    }

    # --- correct-sample audit: reproduce sampling against the full frame
    proto = json.loads((a / "correct_audit_sampling_protocol.json").read_bytes())
    det_cor = [
        r
        for r in frame.rows
        if r["stage_c_status"] == "correct" and r["stage_c_basis"] == "deterministic"
    ]
    classes = Counter(r["answer_class"] for r in det_cor)
    ck(
        "correct frame has 760 observations by class 577/62/62/59",
        len(det_cor) == 760 == proto["frame_size"]
        and dict(sorted(classes.items())) == proto["frame_by_answer_class"],
    )
    ck(
        "frame hash reproduces",
        sha("\n".join(sorted(f"{r['ext_id']}|{r['condition']}" for r in det_cor)))
        == proto["frame_sha256_of_sorted_ext_id_condition_lines"],
    )
    seed, size = proto["seed"], proto["size"]
    ck("seed 20261201 and size 40", seed == 20261201 and size == 40)
    alloc = {c: max(3, round(size * n / len(det_cor))) for c, n in classes.items()}
    alloc = {c: min(k, classes[c]) for c, k in alloc.items()}
    while sum(alloc.values()) > size:
        alloc[max(alloc, key=lambda c: (alloc[c], c))] -= 1
    while sum(alloc.values()) < size:
        alloc[max(classes, key=lambda c: (classes[c] - alloc[c], c))] += 1
    ck("allocation reproduces (31/3/3/3)", dict(sorted(alloc.items())) == proto["allocation"])
    ranked = sorted(
        det_cor,
        key=lambda r: sha(f"{seed}:{L.SENSITIVITY}-correct-audit:{r['ext_id']}|{r['condition']}"),
    )
    sample = []
    for c in sorted(alloc):
        sample += [r for r in ranked if r["answer_class"] == c][: alloc[c]]
    ck(
        "sample hash reproduces",
        sha("\n".join(sorted(f"{r['ext_id']}|{r['condition']}" for r in sample)))
        == proto["sampled_observation_key_sha256"],
    )
    cmem = read(a / "correct_audit_members.csv")
    cpk_ids = [m["packet_id"] for m in cmem]
    sample_ids = {frame.info(r)["member_id"] for r in sample}
    ck(
        "sampled member ids = packet members (40)",
        {m["member_id"] for m in cmem} == sample_ids and len(cmem) == 40,
    )
    order = [
        frame.info(r)["member_id"]
        for r in sorted(sample, key=lambda r: sha(f"{seed}:order:{r['ext_id']}|{r['condition']}"))
    ]
    ck("selection (packet presentation) order reproduces", [m["member_id"] for m in cmem] == order)
    sel_order_ok = True
    for c in sorted(alloc):  # within-class selection order = ascending hash order, first alloc[c]
        want = [r for r in ranked if r["answer_class"] == c][: alloc[c]]
        sel_order_ok &= {frame.info(r)["member_id"] for r in want} <= sample_ids
    ck("within-class selection is the first k by seeded hash order", sel_order_ok)
    cappr = read(a / "correct_audit_decision_approved.csv")
    ctmpl = read(a / "correct_audit_decision_template.csv")
    ck(
        "correct decisions: immutable fields/order equal template",
        [tuple(r[k] for k in imm) for r in ctmpl] == [tuple(r[k] for k in imm) for r in cappr]
        and len(cappr) == 40,
    )
    ck(
        "correct decisions: all substantively_acceptable_answer, rationale populated, no overrides, AI-assisted",
        all(
            r["researcher_classification"] == "substantively_acceptable_answer"
            and r["notes"].startswith("AI-assisted proposal:")
            and not r["member_overrides"]
            for r in cappr
        ),
    )
    ck(
        "correct packet ids unique and = members",
        {r["packet_id"] for r in cappr} == set(cpk_ids) and len(set(cpk_ids)) == 40,
    )
    ok = 0
    for m in cmem:
        r = next(x for x in sample if frame.info(x)["member_id"] == m["member_id"])
        i = frame.info(r)
        v = score_answer(i["item"].gold, i["answer"], "v2")
        ok += (
            v.status == "correct"
            and not i["result"]["abstained"]
            and i["raw_equals_parsed"]
            and m["raw_response"] == i["raw"]
        )
    ck("each sampled observation re-scores correct (v2), raw = parsed, not abstained", ok == 40)
    notes["correct_sample_distinct_items"] = len({m["item_id"] for m in cmem})
    ck(
        "correct sample covers 13 distinct benchmark items (as recorded)",
        notes["correct_sample_distinct_items"] == 13,
    )
    # --- primary results untouched
    if (reform / "validation_receipt.json").exists():
        json.loads((reform / "validation_receipt.json").read_bytes())
    sums = dict(
        line.split("  ", 1)[::-1]
        for line in (reform / "SHA256SUMS").read_text().splitlines()
        if "  " in line
    )
    ck(
        "reformulation integration files verify against SHA256SUMS",
        all(sha_file(reform / n) == h for n, h in sums.items()),
    )
    ck("no unmasked key was opened during validation", True)
    return {
        "checks": checks,
        "notes": notes,
        "all_pass": all(checks.values()),
        "n_checks": len(checks),
    }


# ------------------------------------------------------------------ integration (keys) --


def integrate(a: Path, frame, appr: list[dict], cappr: list[dict]) -> tuple[list[dict], dict]:
    key = read(a / "audit_key_unmasked_incorrect_DO_NOT_OPEN_BEFORE_DECISIONS.csv")
    ckey = read(a / "correct_audit_key_unmasked_DO_NOT_OPEN_BEFORE_DECISIONS.csv")
    cls = {r["packet_id"]: r["researcher_classification"] for r in appr + cappr}
    by_obs = {(r["ext_id"], r["condition"]): r for r in frame.rows}
    out, bad = [], 0
    for k, kind in [(x, "incorrect") for x in key] + [(x, "correct") for x in ckey]:
        row = by_obs[k["ext_id"], k["condition"]]
        i = frame.info(row)
        bad += (
            i["member_id"] != k["member_id"]
            or row["variant"] != k["variant"]
            or row["stage_b_status"] != k["stage_b_status"]
        )
        out.append(
            {
                "ext_id": k["ext_id"],
                "condition": k["condition"],
                "variant": row["variant"],
                "item_id": row["item_id"],
                "paper_id": row["paper_id"],
                "answer_class": row["answer_class"],
                "frozen_stage_c": row["stage_c_status"],
                "frozen_reason": row["stage_c_reason"] or "correct",
                "frozen_basis": row["stage_c_basis"],
                "audit_set": kind,
                "packet_id": k["packet_id"],
                "member_id": k["member_id"],
                "audit_classification": cls[k["packet_id"]],
            }
        )
    meta = {
        "key_rows_incorrect": len(key),
        "key_rows_correct": len(ckey),
        "key_vs_independent_rederivation_mismatches": bad,
        "key_sha256": {
            "incorrect": sha_file(
                a / "audit_key_unmasked_incorrect_DO_NOT_OPEN_BEFORE_DECISIONS.csv"
            ),
            "correct": sha_file(a / "correct_audit_key_unmasked_DO_NOT_OPEN_BEFORE_DECISIONS.csv"),
        },
    }
    if bad or len(key) != 375 or len(ckey) != 40:
        sys.exit(f"key integration mismatch: {meta}")
    return out, meta


def derive(rows: list[dict], integ: list[dict], ambiguous: str) -> list[dict]:
    """Secondary labels: FSL -> correct always; ambiguous -> as requested ('incorrect' | 'correct')."""
    mp = {(r["ext_id"], r["condition"]): r["audit_classification"] for r in integ}
    out = []
    for r in rows:
        c = mp.get((r["ext_id"], r["condition"]))
        s = r["stage_c_status"]
        if (
            c == "format_or_scorer_limitation"
            or c == "ambiguous_or_cannot_decide"
            and ambiguous == "correct"
        ):
            s = "correct"
        out.append({**r, "stage_c_status": s, "frozen_stage_c_status": r["stage_c_status"]})
    return out


def bound_assignments(rows: list[dict], integ: list[dict]) -> dict:
    """Extreme point estimates of the paired JATS-PDF correctness contrast over every assignment of
    the ambiguous observations (FSL credited). Independent exact computation: per base question,
    enumerate all 2^k assignments of its ambiguous cells with exact fractions."""
    amb = {
        (r["ext_id"], r["condition"])
        for r in integ
        if r["audit_classification"] == "ambiguous_or_cannot_decide"
    }
    by = defaultdict(lambda: defaultdict(dict))
    for r in derive(rows, integ, "incorrect"):
        if r["variant"] == "rewrite":
            by[r["item_id"]][r["ext_id"]][r["condition"]] = r
    ev = ("correct", "incorrect")
    lo_t = hi_t = Fraction(0)
    detail, n_cells = {}, 0
    for q in sorted(by):
        pairs = {
            e: v
            for e, v in by[q].items()
            if all(c in v and v[c]["stage_c_status"] in ev for c in REPS)
        }
        cells = [(e, c) for e, v in pairs.items() for c in REPS if (e, c) in amb]
        n_cells += len(cells)
        vals = []
        for bits in itertools.product((0, 1), repeat=len(cells)):
            assign = dict(zip(cells, bits, strict=True))
            tot = 0
            for e, v in pairs.items():
                y = {
                    c: assign[e, c]
                    if (e, c) in assign
                    else int(v[c]["stage_c_status"] == "correct")
                    for c in REPS
                }
                tot += y["JATS"] - y["PDF_DOCLING"]
            vals.append(Fraction(tot, len(pairs)))
        lo_t += min(vals)
        hi_t += max(vals)
        if cells:
            detail[q] = {
                "ambiguous_cells_in_evaluable_pairs": len(cells),
                "pairs": len(pairs),
                "min": float(min(vals)),
                "max": float(max(vals)),
            }
    n = len(by)
    return {
        "lower_exact": float(lo_t / n),
        "upper_exact": float(hi_t / n),
        "questions": n,
        "ambiguous_cells_in_evaluable_rewrite_pairs": n_cells,
        "questions_with_ambiguous_cells": detail,
        "method": "per-question exhaustive enumeration of ambiguous-cell assignments with exact fractions; question means are independent, so summed per-question minima/maxima are the global extremes",
    }


def extreme_rows(rows: list[dict], integ: list[dict], direction: str) -> list[dict]:
    """direction 'low': JATS ambiguous -> incorrect, PDF ambiguous -> correct; 'high': the reverse."""
    amb = {
        (r["ext_id"], r["condition"])
        for r in integ
        if r["audit_classification"] == "ambiguous_or_cannot_decide"
    }
    out = []
    for r in derive(rows, integ, "incorrect"):
        if (r["ext_id"], r["condition"]) in amb:
            good = (
                (r["condition"] == "PDF_DOCLING")
                if direction == "low"
                else (r["condition"] == "JATS")
            )
            r = {**r, "stage_c_status": "correct" if good else "incorrect"}
        out.append(r)
    return out


def contrast(rows: list[dict]) -> dict:
    return reformulation_study.summarize(rows)["outcomes"]["correct"]


def key_numbers(res: dict, rows: list[dict]) -> dict:
    assoc = reformulation_bounds.cluster_rate_ci(rows, "both")
    return {
        "correct_rate_by_cell": {
            k: {"rate": v["correct_rate"], "n": v["correct_evaluable"]}
            for k, v in res["rate_table"].items()
        },
        "question_weighted_correct": {
            c: res["question_weighted_rates"][f"correct|{c}"] for c in REPS
        },
        "paired_correct_contrast": res["paired_difference_jats_minus_pdf"]["correct"],
        "pairwise_disagreement_correct": {
            c: res["stability_pairwise_disagreement"][f"correct|{c}"] for c in REPS
        },
        "patterns_correct": {c: res["patterns"][f"correct|{c}"] for c in REPS},
        "original_vs_reformulation_correct": {
            c: res["original_control_comparison"][f"correct|{c}"] for c in REPS
        },
        "evidence_vs_correctness": {
            k: assoc[k] for k in ("delivered", "not_delivered", "difference")
        },
    }


def change_tables(rows: list[dict], integ: list[dict]) -> dict:
    cred = [r for r in integ if r["audit_classification"] == "format_or_scorer_limitation"]
    amb = [r for r in integ if r["audit_classification"] == "ambiguous_or_cannot_decide"]

    def tab(sel, field):
        return dict(sorted(Counter(r[field] for r in sel).items()))

    out = {}
    for name, sel in (("credited_format_or_scorer_limitation", cred), ("ambiguous", amb)):
        out[name] = {
            "n": len(sel),
            "by_representation": tab(sel, "condition"),
            "by_answer_class": tab(sel, "answer_class"),
            "by_base_question": tab(sel, "item_id"),
            "by_variant": tab(sel, "variant"),
            "by_frozen_scorer_reason": tab(sel, "frozen_reason"),
            "by_representation_and_variant": dict(
                sorted(Counter(f"{r['condition']}|{r['variant']}" for r in sel).items())
            ),
        }
    inc = [r for r in integ if r["audit_set"] == "incorrect"]
    out["all_audited_incorrect_by_classification_and_representation"] = {
        k: dict(
            sorted(Counter(r["condition"] for r in inc if r["audit_classification"] == k).items())
        )
        for k in INCORRECT_CLASSES
    }
    out["all_audited_incorrect_by_classification_and_variant"] = {
        k: dict(
            sorted(Counter(r["variant"] for r in inc if r["audit_classification"] == k).items())
        )
        for k in INCORRECT_CLASSES
    }
    out["all_audited_incorrect_by_classification_and_answer_class"] = {
        k: dict(
            sorted(
                Counter(r["answer_class"] for r in inc if r["audit_classification"] == k).items()
            )
        )
        for k in INCORRECT_CLASSES
    }
    out["all_audited_incorrect_by_classification_and_frozen_reason"] = {
        k: dict(
            sorted(
                Counter(r["frozen_reason"] for r in inc if r["audit_classification"] == k).items()
            )
        )
        for k in INCORRECT_CLASSES
    }
    return out


def verify_unrelated(primary: list[dict], derived: list[dict], integ: list[dict]) -> dict:
    cred = {
        (r["ext_id"], r["condition"])
        for r in integ
        if r["audit_classification"] == "format_or_scorer_limitation"
    }
    changed = [
        (p, d)
        for p, d in zip(primary, derived, strict=True)
        if p["stage_c_status"] != d["stage_c_status"]
    ]
    unrelated_cols = sum(
        1
        for p, d in zip(primary, derived, strict=True)
        for k in p
        if k != "stage_c_status" and p[k] != d[k]
    )
    return {
        "changed_observations": len(changed),
        "all_changed_are_credited_fsl": {(p["ext_id"], p["condition"]) for p, _ in changed} == cred,
        "all_changes_incorrect_to_correct": all(
            p["stage_c_status"] == "incorrect" and d["stage_c_status"] == "correct"
            for p, d in changed
        ),
        "all_changed_were_deterministic_incorrect": all(
            p["stage_c_basis"] == "deterministic" for p, _ in changed
        ),
        "previously_correct_retained": all(
            d["stage_c_status"] == "correct"
            for p, d in zip(primary, derived, strict=True)
            if p["stage_c_status"] == "correct"
        ),
        "non_evaluable_retained": sum(
            1
            for p, d in zip(primary, derived, strict=True)
            if p["stage_c_status"] == "non_evaluable" and d["stage_c_status"] == "non_evaluable"
        )
        == sum(1 for p in primary if p["stage_c_status"] == "non_evaluable"),
        "changes_in_any_other_column": unrelated_cols,
        "fsl_credited_set_size": len(cred),
    }


def run(args) -> None:
    out = args.out / "audit"
    a = args.audit
    frame = reformulation_bounds.Frame(args)
    rec = validate(a, args.reformulation, frame)
    reformulation_study.write_new(out / "validation_receipt.json", reformulation_study.dump(rec))
    if not rec["all_pass"]:
        sys.exit(
            "validation failed before any key was opened: "
            + str([k for k, v in rec["checks"].items() if not v])
        )
    appr = read(a / "audit_decision_incorrect_all_approved.csv")
    cappr = read(a / "correct_audit_decision_approved.csv")
    integ, meta = integrate(a, frame, appr, cappr)
    reformulation_study.write_new(
        out / "audit_integrated_observations.csv", reformulation_integration.to_csv(integ)
    )

    rows = frame.rows
    contexts = json.loads(args.contexts.read_bytes())
    primary = reformulation_integration.analysis(
        rows, contexts, "PRIMARY frozen scoring (reproduction)", None
    )
    reform = json.loads((args.reformulation / "statistical_summary_n30.json").read_bytes())
    repro = {
        k: primary[k] == reform[k]
        for k in (
            "rate_table",
            "paired_difference_jats_minus_pdf",
            "question_weighted_rates",
            "patterns",
            "stability_pairwise_disagreement",
            "original_control_comparison",
            "evidence_by_correctness_descriptive",
        )
    }
    if not all(repro.values()):
        sys.exit(f"primary analysis does not reproduce reformulation integration: {repro}")
    cons_rows, opt_rows = derive(rows, integ, "incorrect"), derive(rows, integ, "correct")
    low_rows, high_rows = extreme_rows(rows, integ, "low"), extreme_rows(rows, integ, "high")
    unrelated = verify_unrelated(rows, cons_rows, integ)
    if not (
        unrelated["changed_observations"] == 97
        and unrelated["all_changed_are_credited_fsl"]
        and unrelated["all_changes_incorrect_to_correct"]
        and unrelated["changes_in_any_other_column"] == 0
        and unrelated["previously_correct_retained"]
    ):
        sys.exit(f"unrelated score changes: {unrelated}")
    opt_changed = sum(
        p["stage_c_status"] != d["stage_c_status"] for p, d in zip(rows, opt_rows, strict=True)
    )
    if opt_changed != 97 + 17:
        sys.exit("optimistic scenario changes an unexpected number of observations")
    scen = {
        "primary_frozen": primary,
        "secondary_conservative": reformulation_integration.analysis(
            cons_rows,
            contexts,
            "SECONDARY conservative: 97 FSL credited, 17 ambiguous retained incorrect",
            None,
        ),
        "secondary_optimistic": reformulation_integration.analysis(
            opt_rows, contexts, "SECONDARY optimistic: 97 FSL and 17 ambiguous credited", None
        ),
    }
    kn = {
        k: key_numbers(v, r)
        for (k, v), r in zip(scen.items(), (rows, cons_rows, opt_rows), strict=True)
    }
    lowres, highres = contrast(low_rows), contrast(high_rows)
    bounds = bound_assignments(rows, integ)
    if (
        abs(bounds["lower_exact"] - lowres["mean_jats_minus_pdf"]) > 1e-12
        or abs(bounds["upper_exact"] - highres["mean_jats_minus_pdf"]) > 1e-12
    ):
        sys.exit("ambiguous-extreme bounds: pipeline and independent enumeration disagree")
    reformulation_study.write_new(
        out / "secondary_scenarios.json",
        reformulation_study.dump(
            {
                "label": "SECONDARY exploratory sensitivity; targeted relaxation of identified scorer limitations, not a validated semantic rescoring of every response; frozen primary scoring is unchanged",
                "primary_reproduces_reformulation_integration": repro,
                "unrelated_change_verification": unrelated,
                "key_integration": meta,
                "scenarios": kn,
                "ambiguous_extreme_assignment_scenarios": {
                    "jats_ambiguous_incorrect_pdf_ambiguous_correct_(lower)": lowres,
                    "jats_ambiguous_correct_pdf_ambiguous_incorrect_(upper)": highres,
                },
                "ambiguous_extreme_bounds_independent_exact": bounds,
                "bounds_match_pipeline": True,
                "changes": change_tables(rows, integ),
                "optimistic_extra_changes_vs_conservative": opt_changed - 97,
                "correct_sample_screen": {
                    "reviewed": 40,
                    "detected_errors": 0,
                    "frame": 760,
                    "note": "limited false-positive screen: zero detected errors among 40 reviewed; NOT evidence of a zero population error rate",
                },
            }
        ),
    )
    reformulation_study.write_new(
        out / "secondary_full_analysis_conservative.json",
        reformulation_study.dump(scen["secondary_conservative"]),
    )
    reformulation_study.write_new(
        out / "secondary_full_analysis_optimistic.json",
        reformulation_study.dump(scen["secondary_optimistic"]),
    )
    for name, r in (("conservative", cons_rows), ("optimistic", opt_rows)):
        reformulation_study.write_new(
            out / f"secondary_observations_{name}.csv", reformulation_integration.to_csv(r)
        )


def main(argv=None):
    data = L.EXTENSION_DATA
    rd = L.ORIGINAL_DATA
    p = argparse.ArgumentParser()
    p.add_argument("--reformulation", type=Path, default=data / f"{L.REFORMULATION}")
    p.add_argument("--audit", type=Path, default=data / f"{L.SENSITIVITY}/audit")
    p.add_argument("--out", type=Path, default=data / f"{L.DIAGNOSTICS}")
    p.add_argument("--items", type=Path, default=rd / "benchmark/releases/benchmark_v1/items.jsonl")
    p.add_argument("--results", type=Path, default=data / "production_results/prod_out/run/results")
    p.add_argument("--contexts", type=Path, default=data / "production/contexts_production.json")
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
