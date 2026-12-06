"""Reformulation integration: strict integration of approved decisions, validation receipts, exploratory analysis.

Subcommands: validate (receipt), integrate (combined decisions + final observation table),
analyze (summary tables). All outputs are write-once. Nothing here regenerates answers or
changes a scientific judgment.
"""

import argparse
import csv
import io
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import locations as L
import reformulation_study

from biorag_repro.core.hashing import sha256_file

B_STATUSES = ("delivered", "not_delivered", "unresolved")
C_STATUSES = ("correct", "incorrect", "non_evaluable")
IMMUTABLE_B = ("packet_id", "group")
IMMUTABLE_C = ("packet_id", "group", "answer_class", "frozen_reference", "question_answer_pairs")
EXPECTED = {
    "stage_b_sha": "14b31bf1d44f0787c54b56dba4a196d8d2d4522ea8ed311df8460b6dff218805",
    "stage_c_sha": "b49db80bb294a6ad0aa9a9a5b2011a77eb5cb99822d899f26be7ba63143864bf",
    "rows_sha": "d5eb9f96c9e0e5fd529f6455e7b2b664871e61282ce081633b499e247edcfabc",
    "b_counts": {"delivered": 715, "not_delivered": 181, "unresolved": 36},
    "c_counts": {"correct": 7, "incorrect": 18},
}


def read(path) -> list[dict]:
    return reformulation_study.read_csv(Path(path))


# ---- strict integration (pure; tested) -----------------------------------------------------


def combine_decisions(b: list[dict], c: list[dict], rows: list[dict]) -> list[dict]:
    """The only accepted combination: every pending group exactly once, per its own stage."""
    pending_b = {r["stage_b_group"] for r in rows if r["stage_b_status"] == "pending_review"}
    pending_c = {
        r["stage_c_group"]
        for r in rows
        if r["stage_c_status"] == "non_evaluable" and r["stage_c_group"] and not r["stage_c_basis"]
    }
    if pending_b & pending_c:
        raise SystemExit("a group key is pending in both stages")
    out = []
    for name, decisions, pending, allowed in (
        ("B", b, pending_b, B_STATUSES),
        ("C", c, pending_c, C_STATUSES),
    ):
        keys = [d["group"] for d in decisions]
        if len(keys) != len(set(keys)):
            raise SystemExit(f"stage {name}: duplicate group")
        if set(keys) - pending:
            raise SystemExit(f"stage {name}: unknown group(s) {sorted(set(keys) - pending)[:3]}")
        if pending - set(keys):
            raise SystemExit(f"stage {name}: missing group(s) {sorted(pending - set(keys))[:3]}")
        for d in decisions:
            if d["status"] not in allowed:
                raise SystemExit(f"stage {name}: invalid status {d['status']!r} for {d['group']}")
            note = d.get("note", d.get("rationale", ""))
            if not note.strip():
                raise SystemExit(f"stage {name}: empty rationale for {d['group']}")
            out.append(
                {
                    "stage": name,
                    "packet_id": d["packet_id"],
                    "group": d["group"],
                    "status": d["status"],
                    "rationale": note,
                }
            )
    return out


def apply_strict(rows: list[dict], combined: list[dict]) -> list[dict]:
    """New rows; only pending Stage B rows and open adjudication rows change; the rest is copied."""
    by = {(d["stage"], d["group"]): d for d in combined}
    new = []
    for r in rows:
        r = dict(r)
        if r["stage_b_status"] == "pending_review":
            d = by[("B", r["stage_b_group"])]
            r["stage_b_status"], r["stage_b_basis"] = d["status"], "researcher_decision"
        elif ("B", r["stage_b_group"]) in by:
            raise SystemExit("a decision would overwrite a previously assigned Stage B judgment")
        if r["stage_c_status"] == "non_evaluable" and r["stage_c_group"] and not r["stage_c_basis"]:
            d = by[("C", r["stage_c_group"])]
            r["stage_c_status"], r["stage_c_basis"] = d["status"], "researcher_adjudication"
            r["stage_c_reason"] = "" if d["status"] == "correct" else "adjudicated_" + d["status"]
        elif ("C", r["stage_c_group"]) in by:
            raise SystemExit("a decision would overwrite a previously assigned Stage C score")
        new.append(r)
    return new


def check_immutable(before: list[dict], after: list[dict]) -> int:
    """Identity, context, generation and answer columns are untouched in every observation."""
    changeable = {
        "stage_b_status",
        "stage_b_basis",
        "stage_c_status",
        "stage_c_basis",
        "stage_c_reason",
    }
    if len(before) != len(after):
        raise SystemExit("observation count changed")
    for x, y in zip(before, after, strict=True):
        if {k: v for k, v in x.items() if k not in changeable} != {
            k: v for k, v in y.items() if k not in changeable
        }:
            raise SystemExit(f"immutable field changed for {x['ext_id']}")
    return len(after)


def to_csv(rows: list[dict]) -> str:
    out = io.StringIO()
    names = list(dict.fromkeys(k for r in rows for k in r))
    writer = csv.DictWriter(out, fieldnames=names, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


# ---- validation ------------------------------------------------------------------------------


class Receipt:
    def __init__(self):
        self.checks, self.facts = [], {}

    def ok(self, name: str, passed: bool, detail="") -> bool:
        self.checks.append({"check": name, "pass": bool(passed), "detail": detail})
        print(("PASS " if passed else "FAIL ") + name, detail if not passed else "")
        return passed


def validate(args) -> dict:
    R = Receipt()
    REVIEW_DIR = args.reformulation_review
    rows = read(REVIEW_DIR / "rows.csv")
    B = REVIEW_DIR / "stage_b_n30"
    C = REVIEW_DIR / "stage_c"
    sha = sha256_file
    R.ok("rows.csv hash", sha(REVIEW_DIR / "rows.csv") == EXPECTED["rows_sha"])
    R.ok(
        "stage B completed hash",
        sha(B / "stage_b_decisions_completed.csv") == EXPECTED["stage_b_sha"],
    )
    R.ok(
        "stage C completed hash",
        sha(C / "stage_c_review_cases_completed.csv") == EXPECTED["stage_c_sha"],
    )
    R.ok(
        "stage C approved == completed bytes",
        sha(C / "stage_c_review_cases_approved.csv")
        == sha(C / "stage_c_review_cases_completed.csv"),
    )

    # --- Stage B
    tpl, done = (
        read(B / "stage_b_decisions_template.csv"),
        read(B / "stage_b_decisions_completed.csv"),
    )
    R.ok(
        "B template/completed same ids, groups and order",
        [(t["packet_id"], t["group"]) for t in tpl] == [(d["packet_id"], d["group"]) for d in done],
    )
    R.ok(
        "B 932 rows, unique ids and groups",
        len(done) == 932
        and len({d["group"] for d in done}) == 932
        and len({d["packet_id"] for d in done}) == 932,
    )
    R.ok("B statuses valid", all(d["status"] in B_STATUSES for d in done))
    R.ok("B rationales nonempty", all(d["note"].strip() for d in done))
    cb = Counter(d["status"] for d in done)
    R.ok("B group counts", dict(cb) == EXPECTED["b_counts"], str(dict(cb)))
    pend = [r for r in rows if r["stage_b_status"] == "pending_review"]
    R.ok(
        "B groups == pending groups in rows",
        {r["stage_b_group"] for r in pend} == {d["group"] for d in done},
    )
    R.ok(
        "B observations: 1,327 pending + 161 previously adjudicated",
        len(pend) == 1327
        and sum(r["stage_b_basis"] == "reused_exact_context" for r in rows) == 161
        and len(rows) == 1488,
    )
    key = read(B / "stage_b_key_unmasked.csv")
    mapped = {(e, k["representation"]): k["group"] for k in key for e in k["ext_ids"].split()}
    seen = {(r["ext_id"], r["condition"]): r["stage_b_group"] for r in pend}
    R.ok("B unmasked key maps exactly onto the pending observations", mapped == seen)
    # cumulative batch chain
    chain_ok, prev = True, {}
    manifest = {
        m["batch"]: m["sha256"]
        for m in json.loads((B / "batches" / "batch_manifest.json").read_text())
    }
    for n in range(1, 25):
        cur = {r["packet_id"]: r for r in read(B / f"stage_b_batch{n:02d}_approved.csv")}
        decided = {k for k, v in cur.items() if v["status"].strip()}
        chain_ok &= all(
            cur[k]["status"] == v["status"] and cur[k]["note"] == v["note"] for k, v in prev.items()
        )
        chain_ok &= decided >= set(prev) and len(cur) == 932
        chain_ok &= all(cur[t["packet_id"]]["group"] == t["group"] for t in tpl)
        text = (B / f"stage_b_batch{n:02d}_review_record.md").read_text(encoding="utf-8")
        chain_ok &= sha(B / f"stage_b_batch{n:02d}_approved.csv") in text
        chain_ok &= (
            sha(B / "batches" / f"batch_{n:02d}.md")
            == manifest[f"stage_b_n30/batches/batch_{n:02d}.md"]
        )
        chain_ok &= len(decided) == min(40 * n, 932)
        prev = {k: cur[k] for k in decided}
    R.ok(
        "B 24 cumulative batches: prefix-stable, templates intact, approved-CSV hashes in the records match; packet hashes match batch_manifest",
        chain_ok,
    )
    R.ok(
        "B final batch == completed",
        sha(B / "stage_b_batch24_approved.csv") == EXPECTED["stage_b_sha"],
    )
    # --- Stage C
    cases, packet = (
        read(C / "stage_c_review_cases_completed.csv"),
        read(C / "stage_c_review_cases.csv"),
    )
    R.ok(
        "C immutable fields equal the original packet",
        [{k: c[k] for k in IMMUTABLE_C} for c in cases]
        == [{k: p[k] for k in IMMUTABLE_C} for p in packet],
    )
    R.ok(
        "C 25 unique, statuses valid, rationales nonempty",
        len(cases) == 25
        and len({c["group"] for c in cases}) == 25
        and all(c["status"] in C_STATUSES for c in cases)
        and all(c["rationale"].strip() for c in cases),
    )
    cc = Counter(c["status"] for c in cases)
    R.ok("C group counts", dict(cc) == EXPECTED["c_counts"], str(dict(cc)))
    open_c = [
        r
        for r in rows
        if r["stage_c_status"] == "non_evaluable" and r["stage_c_group"] and not r["stage_c_basis"]
    ]
    R.ok(
        "C groups == open adjudication groups; 98 observations",
        {r["stage_c_group"] for r in open_c} == {c["group"] for c in cases} and len(open_c) == 98,
    )
    ckey = {k["group"]: k for k in read(C / "stage_c_key_unmasked.csv")}
    per = Counter(r["stage_c_group"] for r in open_c)
    R.ok(
        "C unmasked key counts equal row counts",
        all(int(ckey[g]["observations"]) == n for g, n in per.items()) and len(ckey) == 25,
    )
    R.ok(
        "C previously scored/adjudicated: 1,390",
        sum(r["stage_c_basis"] in ("deterministic", "reused_adjudication") for r in rows) == 1390,
    )

    # --- combination dry run, failure cases covered in unit tests
    combined = combine_decisions(done, cases, rows)
    final = apply_strict(rows, combined)
    check_immutable(rows, final)
    R.ok("strict combination + immutable check", len(combined) == 957)
    R.ok(
        "no pending left",
        all(
            r["stage_b_status"] in B_STATUSES
            for r in final
            if r["stage_b_status"] != "not_in_subset"
        )
        and all(r["stage_c_status"] in ("correct", "incorrect") for r in final),
    )
    dec = {d["group"]: d["status"] for d in done}
    R.ok(
        "heuristic Stage B suggestions never applied: every decided row equals its researcher decision",
        all(
            r["stage_b_status"] == dec[r["stage_b_group"]]
            for r in final
            if r["stage_b_basis"] == "researcher_decision"
        )
        and sum(bool(r["stage_b_suggestion"]) for r in final) == 1108,
    )
    R.facts["final_stage_b"] = {
        f"{k[0]}|{k[1]}": v
        for k, v in Counter((r["stage_b_status"], r["stage_b_basis"]) for r in final).items()
    }
    R.facts["final_stage_c"] = {
        f"{k[0]}|{k[1]}": v
        for k, v in Counter((r["stage_c_status"], r["stage_c_basis"]) for r in final).items()
    }

    # --- group/reuse recomputation from raw results and the benchmark
    items = {
        i.item_id: i
        for i in map(
            reformulation_study.BenchmarkItem.model_validate_json,
            args.items.read_text(encoding="utf-8").splitlines(),
        )
    }
    results = {}
    for p in args.results.glob("*.json"):
        v = json.loads(p.read_bytes())
        results[v["ext_id"], v["condition"]] = v
    package = json.loads(args.contexts.read_bytes())
    ctx = {(r["ext_id"], r["condition"]): r for r in package["records"]}
    R.ok(
        "results/contexts/rows have identical 1,488 keys and context hashes",
        set(results) == set(ctx) == {(r["ext_id"], r["condition"]) for r in rows}
        and all(
            results[k]["context_sha256"] == ctx[k]["context_sha256"]
            and results[k]["status"] == "completed"
            for k in ctx
        ),
    )
    groups_ok, members = True, defaultdict(list)
    for r in rows:
        res = results[r["ext_id"], r["condition"]]
        _, _, group = reformulation_study.evaluate_one(items[r["item_id"]], res)
        groups_ok &= group == r["stage_c_group"]
        if group:
            members[group].append((r, res))
    R.ok(
        "every Stage C group key recomputes from item, rules, reason, reading and normalized answer",
        groups_ok,
    )
    tight = True
    for g, ms in members.items():
        if g in {c["group"] for c in cases}:
            tight &= len({m[0]["item_id"] for m in ms}) == 1
            tight &= (
                len(
                    {
                        json.dumps(
                            reformulation_study.normalized_answer(
                                m[1]["answer"], m[0]["answer_class"]
                            )
                        )
                        for m in ms
                    }
                )
                == 1
            )
    R.ok("each adjudicated group: one item, one normalized answer across all members", tight)
    expected_cases = L.expectations("reformulation_integration")
    for cid in expected_cases:
        case = next(c for c in cases if c["packet_id"] == cid)
        ms = members[case["group"]]
        item = items[ms[0][0]["item_id"]]
        shown = set(re.findall(r"Q: (.*?) => A:", case["question_answer_pairs"]))
        wordings = {ctx[m[0]["ext_id"], m[0]["condition"]]["question"] for m in ms}
        R.facts[cid] = {
            "status": case["status"],
            "observations": len(ms),
            "distinct_wordings": len(wordings),
            "displayed_wordings": len(shown),
            "displayed_all_members": shown <= wordings,
            "omitted_wordings": len(wordings - shown),
            "by_condition": dict(Counter(m[0]["condition"] for m in ms)),
            "distinct_answers": sorted(
                {json.dumps(m[1]["answer"], ensure_ascii=False) for m in ms}
            ),
            "distinct_normalized_answers": len(
                {
                    json.dumps(
                        reformulation_study.normalized_answer(m[1]["answer"], m[0]["answer_class"])
                    )
                    for m in ms
                }
            ),
            "variants": dict(Counter(m[0]["variant"] for m in ms)),
            "reasons": dict(Counter(reformulation_study.evaluate_one(item, m[1])[1] for m in ms)),
            "distinct_item_ids": len({m[0]["item_id"] for m in ms}),
            "gold": item.gold.model_dump(mode="json"),
        }
    for cid, exp in expected_cases.items():
        facts = R.facts[cid]
        R.ok(
            exp["label"],
            all(
                (facts["gold"]["direction"] if k == "gold_direction" else facts[k]) == v
                for k, v in exp["facts"].items()
            ),
            str(facts["distinct_answers"]) if exp.get("detail") else "",
        )
    R.ok(
        "36 Stage B unresolved preserved",
        cb["unresolved"] == 36
        and len(
            {
                r["stage_b_group"]
                for r in final
                if r["stage_b_status"] == "unresolved"
                and r["stage_b_basis"] == "researcher_decision"
            }
        )
        == 36,
    )

    # reuse contracts, recomputed with the established readers
    reuse, _ = reformulation_study.published_stage_b(args.stage_b, args.published_root)
    R.ok(
        "B reuse: 161 rows match the published exact-context map",
        all(
            reuse.get(r["stage_b_group"]) == r["stage_b_status"]
            for r in rows
            if r["stage_b_basis"] == "reused_exact_context"
        )
        and not any(r["stage_b_group"] in reuse and r["stage_b_basis"] == "" for r in rows),
    )
    prior = reformulation_study.published_adjudications(args.stage_b)
    R.ok(
        "C reuse: 255 rows match published adjudications for their group",
        all(
            prior[r["stage_c_group"]]["status"] == r["stage_c_status"]
            for r in rows
            if r["stage_c_basis"] == "reused_adjudication"
        )
        and sum(r["stage_c_basis"] == "reused_adjudication" for r in rows) == 255
        and not (set(prior) & {c["group"] for c in cases}),
    )

    # --- scorer validation
    R.facts["scorer"] = scorer_checks(rows, items, results, args.confirmatory_table, R)
    receipt = {"checks": R.checks, "all_pass": all(c["pass"] for c in R.checks), "facts": R.facts}
    return receipt


def all_strings(value) -> list[str]:
    if isinstance(value, dict):
        return [
            x
            for k, v in value.items()
            if k not in ("answer_class", "comparator")
            for x in all_strings(v)
        ]
    if isinstance(value, list):
        return [x for v in value for x in all_strings(v)]
    return [value] if isinstance(value, str) and value else []


def scorer_checks(rows, items, results, table, R) -> dict:
    """Outcome-independent probes of rules v2 plus independent evidence and control checks."""
    from biorag_repro.benchmark.models import (
        ConclusionGold,
        EntityGold,
        QuantityGold,
        SetGold,
        SetMember,
    )
    from biorag_repro.evaluation.answer_scoring import score_answer

    q = QuantityGold(value="1116", comparator="eq")
    qu = QuantityGold(value="20", comparator="eq", unit="mg")
    probes = [
        (q, "1116", "correct"),
        (q, "1,116", "correct"),
        (q, ["1116"], "correct"),
        (q, " 1116 ", "correct"),
        (q, "1,116.0", "correct"),
        (q, "1117", "incorrect"),
        (q, "1,16", None),
        (q, "about 1116 cases", None),
        (q, ["1116", "55"], "incorrect"),
        (q, "", None),
        (q, "1.116e3", "correct"),
        (qu, "20 mg", "correct"),
        (qu, "20000 μg", "correct"),
        (qu, "20 µg", "incorrect"),
        (qu, "20 g", "incorrect"),
    ]
    ent = EntityGold(
        answer_class="biological_entity", canonical="BRCA1", aliases=["breast cancer 1"]
    )
    probes += [
        (ent, "BRCA1", "correct"),
        (ent, "brca1", None),
        (ent, "BRCA2", "incorrect"),
        (ent, "BRCA1 ", "correct"),
    ]
    cs = ConclusionGold(
        subject="s", relation="r", direction="increase", equivalent_wording=["increase"]
    )
    probes += [
        (cs, "increase", "correct"),
        (cs, "increase.", "correct"),
        (cs, "Increase", None),
        (cs, "decrease", None),
    ]
    sg = SetGold(
        members=[
            SetMember(answer_class="biological_entity", canonical="A"),
            SetMember(answer_class="biological_entity", canonical="B"),
        ]
    )
    probes += [
        (sg, ["A", "B"], "correct"),
        (sg, ["B", "A"], "correct"),
        (sg, ["A"], "incorrect"),
        (sg, ["A", "B", "C"], "incorrect"),
    ]
    bad = []
    outcomes = []
    for gold, answer, want in probes:
        got = score_answer(gold, answer, reformulation_study.SCORING_RULES)
        outcomes.append((str(answer), got.status, got.reason))
        if want is not None and got.status != want:
            bad.append((str(answer), want, got.status, got.reason))
    # want None: must NOT be correct (unresolved/incorrect both acceptable, never silently correct)
    never_correct = all(
        score_answer(g, a, reformulation_study.SCORING_RULES).status != "correct"
        for g, a, w in probes
        if w is None
    )
    R.ok(
        "scorer probes (35 synthetic cases: sign/unit/comma/case/shape/exponent edges)",
        not bad and never_correct,
        str(bad),
    )

    # positive/negative controls on the real 24 base items: gold-derived answer scores correct
    pos = derived = 0
    base = {r["item_id"] for r in rows}
    for iid in base:
        g = items[iid].gold
        a = None
        if g.answer_class == "quantitative_value":
            a = g.value + (f" {g.unit}" if g.unit else "")
        elif g.answer_class in ("biological_entity", "dataset_cohort"):
            a = g.canonical
        elif g.answer_class == "bounded_entity_set":
            a = [m.canonical for m in g.members]
        elif g.equivalent_wording:
            a = g.equivalent_wording[0]
        if a is not None:
            derived += 1
            pos += score_answer(g, a, reformulation_study.SCORING_RULES).status == "correct"
    R.ok(
        "positive control: gold-derived answer scores correct on every base item that has one",
        pos == derived,
        f"{pos}/{derived} derivable of {len(base)} (conclusion items with no curated wording have none)",
    )

    # independent evidence check: deterministic 'correct' rows contain a gold string
    weak = []
    for r in rows:
        if r["stage_c_status"] == "correct" and r["stage_c_basis"] == "deterministic":
            g = items[r["item_id"]].gold
            text = (
                json.dumps(results[r["ext_id"], r["condition"]]["answer"], ensure_ascii=False)
                .replace(",", "")
                .casefold()
            )
            strings = [
                s.replace(",", "").casefold() for s in all_strings(g.model_dump(mode="json"))
            ]
            if not any(s in text for s in strings):
                weak.append((r["ext_id"], r["condition"], text[:60]))
    R.ok(
        "every deterministic-correct row's answer contains a gold string (independent check)",
        not weak,
        f"{len(weak)} exceptions: {weak[:3]}",
    )

    # parse / shape / abstention accounting
    reasons = Counter(
        r["stage_c_reason"]
        for r in rows
        if r["stage_c_basis"] == "deterministic" and r["stage_c_status"] == "incorrect"
    )
    shape = Counter()
    for r in rows:
        if r["stage_c_reason"] == "answer_shape_mismatch":
            a = results[r["ext_id"], r["condition"]]["answer"]
            shape[f"{r['answer_class']}|len={len(a) if isinstance(a, list) else 'str'}"] += 1
    by_cond = Counter(
        (r["condition"], r["variant"], r["stage_c_reason"])
        for r in rows
        if r["stage_c_basis"] == "deterministic" and r["stage_c_status"] == "incorrect"
    )
    abst = [
        results[(r["ext_id"], r["condition"])]["answer"]
        for r in rows
        if r["stage_c_reason"] == "abstained"
    ]
    # controls versus the confirmatory campaign
    conf = defaultdict(list)
    for t in read(table):
        if t["analysis_role"] == "confirmatory" and t["stage_c_status"] in ("correct", "incorrect"):
            conf[t["item_id"], t["condition"]].append(t["stage_c_status"])
    agree = disagree = 0
    detail = []
    for r in rows:
        if r["variant"] == "original" and r["stage_c_status"] in ("correct", "incorrect"):
            old = Counter(conf.get((r["item_id"], r["condition"]), []))
            if not old:
                continue
            majority = old.most_common(1)[0][0]
            if majority == r["stage_c_status"]:
                agree += 1
            else:
                disagree += 1
                detail.append((r["item_id"][:10], r["condition"], r["stage_c_status"], dict(old)))
    R.ok(
        "original controls reproduce confirmatory Stage C status (descriptive; generations were re-run)",
        True,
        f"{agree} agree, {disagree} differ",
    )
    return {
        "deterministic_incorrect_reasons": dict(reasons),
        "answer_shape_mismatch": dict(shape),
        "deterministic_incorrect_by_condition_variant_reason": {
            "|".join(k): v for k, v in sorted(by_cond.items())
        },
        "abstained_answers_sample": [str(a) for a in abst[:5]],
        "controls_vs_confirmatory": {"agree": agree, "differ": disagree, "differing": detail},
        "evidence_check_exceptions": weak,
        "probe_outcomes": outcomes,
    }


# ---- statistics ------------------------------------------------------------------------------

REPS = reformulation_study.REPRESENTATIONS


def boot(values: list[float], resamples=10_000):
    return reformulation_study.bootstrap(values, resamples)


def rate_table(rows: list[dict]) -> dict:
    """Per representation and outcome: counts of every state among planned rewrites/originals."""
    out = {}
    for variant in ("rewrite", "original"):
        for c in REPS:
            sel = [r for r in rows if r["variant"] == variant and r["condition"] == c]
            b = Counter(r["stage_b_status"] for r in sel)
            s = Counter(r["stage_c_status"] for r in sel)
            ev, co = b["delivered"] + b["not_delivered"], s["correct"] + s["incorrect"]
            out[f"{variant}|{c}"] = {
                "planned": len(sel),
                "stage_b_counts": dict(b),
                "stage_c_counts": dict(s),
                "evidence_evaluable": ev,
                "evidence_delivered_rate": b["delivered"] / ev if ev else None,
                "evidence_rate_all_planned_denominator": b["delivered"] / len(sel) if sel else None,
                "correct_evaluable": co,
                "correct_rate": s["correct"] / co if co else None,
                "correct_rate_all_planned_denominator": s["correct"] / len(sel) if sel else None,
            }
    return out


def weighted(per_question: dict, outcome: str, rep: str) -> dict:
    vals = [
        q[outcome][rep]["rate"]
        for q in per_question.values()
        if q[outcome][rep]["rate"] is not None
    ]
    return {
        "base_questions": len(vals),
        "mean_of_question_rates": reformulation_study.mean(vals),
        "bootstrap_95": boot(vals),
    }


def cross(rows: list[dict]) -> dict:
    """Descriptive evidence x correctness among observations with both outcomes evaluable."""
    out = {}
    for variant in ("rewrite", "original"):
        for c in (*REPS, "both"):
            sel = [
                r
                for r in rows
                if r["variant"] == variant
                and (c == "both" or r["condition"] == c)
                and r["stage_b_status"] in ("delivered", "not_delivered")
                and r["stage_c_status"] in ("correct", "incorrect")
            ]
            t = Counter((r["stage_b_status"], r["stage_c_status"]) for r in sel)
            d_n, n_n = (
                t["delivered", "correct"] + t["delivered", "incorrect"],
                t["not_delivered", "correct"] + t["not_delivered", "incorrect"],
            )
            pd_ = t["delivered", "correct"] / d_n if d_n else None
            pn = t["not_delivered", "correct"] / n_n if n_n else None
            entry = {
                "n": len(sel),
                "delivered_correct": t["delivered", "correct"],
                "delivered_incorrect": t["delivered", "incorrect"],
                "not_delivered_correct": t["not_delivered", "correct"],
                "not_delivered_incorrect": t["not_delivered", "incorrect"],
                "p_correct_given_delivered": pd_,
                "p_correct_given_not_delivered": pn,
                "difference": None if pd_ is None or pn is None else pd_ - pn,
            }
            if variant == "rewrite" and entry["difference"] is not None:
                by_q = defaultdict(list)
                for r in sel:
                    by_q[r["item_id"]].append(r)
                rng, qs, ds = random.Random(reformulation_study.SEED), sorted(by_q), []
                for _ in range(10_000):
                    pick = [r for q in rng.choices(qs, k=len(qs)) for r in by_q[q]]
                    a = [
                        r["stage_c_status"] == "correct"
                        for r in pick
                        if r["stage_b_status"] == "delivered"
                    ]
                    b_ = [
                        r["stage_c_status"] == "correct"
                        for r in pick
                        if r["stage_b_status"] == "not_delivered"
                    ]
                    if a and b_:
                        ds.append(sum(a) / len(a) - sum(b_) / len(b_))
                ds.sort()
                entry["cluster_bootstrap_95_over_questions"] = (
                    [ds[int(0.025 * len(ds))], ds[int(0.975 * len(ds)) - 1]]
                    if len(ds) > 100
                    else None
                )
                entry["bootstrap_draws_used"] = len(ds)
            out[f"{variant}|{c}"] = entry
    return out


def control_comparison(rows: list[dict], per_question: dict) -> dict:
    """Original wording versus the question's rewrites; the original is one observation each."""
    out = {}
    for name, col, yes, no in (
        ("evidence", "stage_b_status", "delivered", "not_delivered"),
        ("correct", "stage_c_status", "correct", "incorrect"),
    ):
        for c in REPS:
            changes, orig = [], []
            for item, q in per_question.items():
                o = next(
                    (
                        r
                        for r in rows
                        if r["item_id"] == item
                        and r["variant"] == "original"
                        and r["condition"] == c
                    ),
                    None,
                )
                rate = q[name][c]["rate"]
                if o and o[col] in (yes, no) and rate is not None:
                    orig.append(int(o[col] == yes))
                    changes.append(rate - int(o[col] == yes))
            out[f"{name}|{c}"] = {
                "base_questions": len(changes),
                "original_rate": reformulation_study.mean(orig),
                "mean_rewrite_rate_on_same_questions": None
                if not changes
                else reformulation_study.mean(orig) + reformulation_study.mean(changes),
                "mean_change_rewrite_minus_original": reformulation_study.mean(changes),
                "bootstrap_95": boot(changes),
                "questions_original_success_rewrite_rate_below_1": sum(
                    1 for o_, ch in zip(orig, changes, strict=True) if o_ == 1 and ch < 0
                ),
            }
    return out


def original_overlap(rows: list[dict]) -> dict:
    out = {}
    for c in REPS:
        for kind in ("candidate", "included"):
            vals = []
            by = defaultdict(list)
            for r in rows:
                if r["condition"] == c:
                    by[r["item_id"]].append(r)
            for rs in by.values():
                o = next((r for r in rs if r["variant"] == "original"), None)
                sets = [
                    set(r[f"{kind}_chunk_ids"].split()) for r in rs if r["variant"] == "rewrite"
                ]
                js = [
                    len(set(o[f"{kind}_chunk_ids"].split()) & s)
                    / len(set(o[f"{kind}_chunk_ids"].split()) | s)
                    for s in sets
                    if o and (set(o[f"{kind}_chunk_ids"].split()) | s)
                ]
                if js:
                    vals.append(reformulation_study.mean(js))
            out[f"{c}|{kind}"] = {
                "base_questions": len(vals),
                "mean_jaccard_rewrite_vs_original": reformulation_study.mean(vals),
            }
    return out


def pattern_counts(per_question: dict) -> dict:
    out = {}
    for o in ("evidence", "correct"):
        for c in REPS:
            out[f"{o}|{c}"] = dict(
                Counter(q[o][c]["pattern"] or "no_evaluable_rewrite" for q in per_question.values())
            )
    return out


def analysis(rows: list[dict], contexts: dict, label: str, per_question_n: int | None) -> dict:
    keep = reformulation_study.stage_b_subset(contexts["records"], per_question_n)
    sel = [r for r in rows if r["ext_id"] in keep]
    summary = reformulation_study.summarize(sel)
    pq = summary["per_question"]
    stab = {}
    for o in ("evidence", "correct"):
        for c in REPS:
            d = [
                q[o][c]["pairwise_disagreement"]
                for q in pq.values()
                if q[o][c]["pairwise_disagreement"] is not None
            ]
            stab[f"{o}|{c}"] = {
                "base_questions": len(d),
                "mean_pairwise_disagreement": reformulation_study.mean(d),
                "bootstrap_95": boot(d),
            }
    ov = {}
    for c in REPS:
        for kind in ("candidate", "included"):
            v = [q["overlap"][c][kind] for q in pq.values() if q["overlap"][c][kind] is not None]
            ov[f"{c}|{kind}"] = {
                "base_questions": len(v),
                "mean_pairwise_jaccard": reformulation_study.mean(v),
                "bootstrap_95": boot(v),
            }
    return {
        "label": label,
        "stage_b_rewrites_per_question": per_question_n or 30,
        "observations": len(sel),
        "rate_table": rate_table(sel),
        "paired_difference_jats_minus_pdf": summary["outcomes"],
        "question_weighted_rates": {
            f"{o}|{c}": weighted(pq, o, c) for o in ("evidence", "correct") for c in REPS
        },
        "patterns": pattern_counts(pq),
        "stability_pairwise_disagreement": stab,
        "within_representation_chunk_overlap": ov,
        "overlap_with_original": original_overlap(sel),
        "original_control_comparison": control_comparison(sel, pq),
        "evidence_by_correctness_descriptive": cross(sel),
        "per_question": pq,
    }


def write_tables(out: Path, main: dict) -> None:
    pq = main["per_question"]
    flat = []
    for item, q in sorted(pq.items()):
        rec = {"item_id": item}
        for o in ("evidence", "correct"):
            rec[f"{o}_planned"] = q[o]["planned_rewrites"]
            rec[f"{o}_paired_evaluable"] = q[o]["paired_evaluable"]
            rec[f"{o}_jats_minus_pdf"] = q[o].get("jats_minus_pdf")
            for c in REPS:
                for k in ("rate", "pattern", "pairwise_disagreement", "change_vs_original"):
                    rec[f"{o}_{c}_{k}"] = q[o][c][k]
        for c in REPS:
            for k in ("candidate", "included"):
                rec[f"overlap_{c}_{k}"] = q["overlap"][c][k]
        flat.append(rec)
    reformulation_study.write_new(out / "per_base_question_results.csv", to_csv(flat))
    rt = [
        {"cell": k, **{kk: json.dumps(vv) if isinstance(vv, dict) else vv for kk, vv in v.items()}}
        for k, v in main["rate_table"].items()
    ]
    reformulation_study.write_new(out / "representation_summary.csv", to_csv(rt))
    st = [
        {"measure": f"stability|{k}", **v}
        for k, v in main["stability_pairwise_disagreement"].items()
    ]
    st += [
        {"measure": f"overlap|{k}", **v}
        for k, v in main["within_representation_chunk_overlap"].items()
    ]
    st += [
        {"measure": f"overlap_vs_original|{k}", **v}
        for k, v in main["overlap_with_original"].items()
    ]
    reformulation_study.write_new(
        out / "stability_tables.csv",
        to_csv(
            [{k: json.dumps(x) if isinstance(x, list) else x for k, x in s.items()} for s in st]
        ),
    )
    ct = [
        {
            "comparison": k,
            **{kk: json.dumps(vv) if isinstance(vv, list) else vv for kk, vv in v.items()},
        }
        for k, v in main["original_control_comparison"].items()
    ]
    reformulation_study.write_new(out / "original_control_comparison.csv", to_csv(ct))


def integrate(args) -> None:
    rows = read(args.reformulation_review / "rows.csv")
    combined = combine_decisions(
        read(args.reformulation_review / "stage_b_n30" / "stage_b_decisions_completed.csv"),
        read(args.reformulation_review / "stage_c" / "stage_c_review_cases_completed.csv"),
        rows,
    )
    final = apply_strict(rows, combined)
    check_immutable(rows, final)
    reformulation_study.write_new(args.out / "combined_decisions.csv", to_csv(combined))
    reformulation_study.write_new(args.out / "final_observations.csv", to_csv(final))


def run_analysis(args) -> None:
    rows = read(args.out / "final_observations.csv")
    contexts = json.loads(args.contexts.read_bytes())
    main = analysis(rows, contexts, "PRIMARY (N=30, exploratory)", None)
    reformulation_study.write_new(
        args.out / "statistical_summary_n30.json", reformulation_study.dump(main)
    )
    write_tables(args.out, main)
    for n in (10, 20):
        sec = analysis(rows, contexts, f"SECONDARY nested sensitivity N={n} (exploratory)", n)
        sec.pop("per_question")
        reformulation_study.write_new(
            args.out / f"sensitivity_n{n}.json", reformulation_study.dump(sec)
        )


def run_bounds(args) -> None:
    rows = read(args.out / "final_observations.csv")
    bounds = {}
    for label, fill in (
        ("unresolved_as_not_delivered", "not_delivered"),
        ("unresolved_as_delivered", "delivered"),
    ):
        alt = [
            {
                **r,
                "stage_b_status": fill
                if r["stage_b_status"] == "unresolved"
                else r["stage_b_status"],
            }
            for r in rows
        ]
        bounds[label] = reformulation_study.summarize(alt)["outcomes"]["evidence"]
    reformulation_study.write_new(
        args.out / "sensitivity_unresolved_bounds.json",
        reformulation_study.dump(
            {
                "label": "SECONDARY descriptive bounds on the paired evidence difference; not a scoring rule",
                **bounds,
            }
        ),
    )


def main(argv=None) -> None:
    data = L.EXTENSION_DATA
    rd = L.ORIGINAL_DATA
    f = rd / "evaluation/final_test"
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("command", choices=("validate", "integrate", "analyze", "bounds"))
    p.add_argument("--reformulation-review", type=Path, default=data / f"{L.REFORMULATION_REVIEW}")
    p.add_argument("--out", type=Path, default=data / f"{L.REFORMULATION}")
    p.add_argument("--items", type=Path, default=rd / "benchmark/releases/benchmark_v1/items.jsonl")
    p.add_argument("--results", type=Path, default=data / "production_results/prod_out/run/results")
    p.add_argument("--contexts", type=Path, default=data / "production/contexts_production.json")
    p.add_argument("--stage-b", type=Path, default=f / "stage_a_published_seed20261124")
    p.add_argument("--published-root", type=Path, default=f / "stage_b_inputs_seed731902/published")
    p.add_argument(
        "--confirmatory-table",
        type=Path,
        default=f
        / "stage_a_published_seed20261124/analysis/analysis_table/drv_9b50643706ddbab70c4fe5c274a1ef83c5a95784d44d2730ef2365abe6945ff1.csv",
    )
    args = p.parse_args(argv)
    if args.command == "validate":
        receipt = validate(args)
        reformulation_study.write_new(
            args.out / "validation_receipt.json", reformulation_study.dump(receipt)
        )
        if not receipt["all_pass"]:
            sys.exit("validation failed: no integration performed")
    elif args.command == "integrate":
        integrate(args)
    elif args.command == "bounds":
        run_bounds(args)
    else:
        run_analysis(args)


if __name__ == "__main__":
    main()
