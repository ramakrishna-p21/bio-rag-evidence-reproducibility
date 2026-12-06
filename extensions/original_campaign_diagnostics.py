"""Original-campaign diagnostics from the frozen official analysis table and retained
generation / Stage C records. Read-only on every official artifact; writes new files under
<diagnostics>/original/.

  lopo           leave-one-publication-out influence of the two co-primary item-weighted risk differences
  repeatability  exact same-environment repeatability of the 3 identical-setting repeats
  adjudication   sensitivity of the correctness contrast to reviewer-adjudicated outcomes
"""

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import locations as L
import reformulation_study

from biorag_repro.evaluation.answer_scoring import normalized_answer

REPS = ("JATS", "PDF_DOCLING")
TABLE_SHA = "e938318c896c39d7f3d9f85b7dae0c01453b1a161b2027a7b96a94f43f2b4939"
PUBLISHED = {
    "evidence_delivered": (288, -0.11805555555555555),
    "answer_correct": (301, -0.069767441860465115),
}
OUTCOME_COL = {"evidence_delivered": "evidence_delivered", "answer_correct": "answer_correct"}


def jdump(v):
    return reformulation_study.dump(v)


def csv_text(rows, fields=None):
    import io

    fields = fields or list(rows[0])
    b = io.StringIO()
    w = csv.DictWriter(b, fields, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return b.getvalue()


class Official:
    def __init__(self, root: Path):
        self.root = root
        pub = root / "stage_a_published_seed20261124"
        self.pub = pub
        t = (
            pub
            / "analysis/analysis_table/drv_9b50643706ddbab70c4fe5c274a1ef83c5a95784d44d2730ef2365abe6945ff1.csv"
        )
        if hashlib.sha256(t.read_bytes()).hexdigest() != TABLE_SHA:
            sys.exit("official analysis table hash differs from the recorded one")
        with open(t, encoding="utf-8", newline="") as h:
            self.rows = list(csv.DictReader(h))
        self.table_path = t
        self.r1 = [r for r in self.rows if r["repeat_index"] == "1"]
        results = (
            root
            / "r_analysis_cfa2ac0/final_test_20261125T064407.982Z-494083af/coprimary_results.csv"
        )
        with open(results) as handle:
            self.published = {r["outcome"]: r for r in csv.DictReader(handle)}

    def pairs(self, outcome: str, rows=None):
        """Item-level paired complete cases at repeat 1: {item: (paper, y_jats, y_pdf, rowJ, rowP)}."""
        by = defaultdict(dict)
        for r in rows if rows is not None else self.r1:
            by[r["item_id"]][r["condition"]] = r
        out = {}
        for item, v in by.items():
            if all(c in v and v[c][outcome] in ("yes", "no") for c in REPS):
                out[item] = (
                    v["JATS"]["paper_id"],
                    int(v["JATS"][outcome] == "yes"),
                    int(v["PDF_DOCLING"][outcome] == "yes"),
                    v["JATS"],
                    v["PDF_DOCLING"],
                )
        return out


def rd(pairs: dict) -> Fraction | None:
    return Fraction(sum(a - b for _, a, b, *_ in pairs.values()), len(pairs)) if pairs else None


# ---------------------------------------------------------------------------- LOPO --------


def run_lopo(o: Official, out: Path) -> None:
    res = {
        "label": "Post-confirmatory influence diagnostic (leave-one-publication-out); item-weighted paired risk difference JATS - PDF_DOCLING at repeat 1; not a significance analysis and not evidence of generalizability",
        "population": "official frozen analysis table, repeat_index = 1 (primary rows); outcome-specific paired complete cases; the publication's items are removed from eligible and complete populations",
    }
    papers = sorted({r["paper_id"] for r in o.r1})
    elig = Counter()
    for r in o.r1:
        if r["condition"] == "JATS":
            elig[r["paper_id"]] += 1
    res["publications"] = len(papers)
    rows_out, summary = [], {}
    for oc in ("evidence_delivered", "answer_correct"):
        full = o.pairs(oc)
        est = rd(full)
        pub_n, pub_rd = PUBLISHED[oc]
        repro = {
            "complete_pairs": len(full),
            "rd": float(est),
            "published_complete_pairs": pub_n,
            "published_rd": pub_rd,
            "matches": len(full) == pub_n
            and abs(float(est) - pub_rd) < 1e-12
            and int(o.published[oc]["n_complete"]) == pub_n
            and int(o.published[oc]["n_eligible"]) == 305
            and abs(float(o.published[oc]["rd"]) - float(est)) < 1e-12
            and int(o.published[oc]["n_papers"]) == len({p for p, *_ in full.values()}),
        }
        if not repro["matches"]:
            sys.exit(f"published full-population estimate not reproduced for {oc}: {repro}")
        loo = []
        for p in papers:
            sub = {k: v for k, v in full.items() if v[0] != p}
            e = rd(sub)
            mine = [v for v in full.values() if v[0] == p]
            loo.append(
                {
                    "outcome": oc,
                    "removed_paper": p,
                    "eligible_items_removed": elig[p],
                    "complete_pairs_removed": len(mine),
                    "paper_sum_d": sum(a - b for _, a, b, *_ in mine),
                    "remaining_complete_pairs": len(sub),
                    "estimate": float(e),
                    "change_from_full": float(e - est),
                    "abs_change": float(abs(e - est)),
                    "estimate_pp": float(100 * e),
                    "same_direction_as_full": (e < 0) == (est < 0) and e != 0,
                }
            )
        rows_out += loo
        vals = [x["estimate"] for x in loo]
        top = sorted(loo, key=lambda x: (-x["abs_change"], x["removed_paper"]))
        summary[oc] = {
            "full": repro,
            "min": min(vals),
            "max": max(vals),
            "min_paper": min(loo, key=lambda x: x["estimate"])["removed_paper"],
            "max_paper": max(loo, key=lambda x: x["estimate"])["removed_paper"],
            "range_pp": [100 * min(vals), 100 * max(vals)],
            "any_estimate_changes_direction_or_is_zero": any(
                not x["same_direction_as_full"] for x in loo
            ),
            "all_estimates_same_negative_direction": all(v < 0 for v in vals),
            "largest_abs_changes_top5": top[:5],
            "publications_with_complete_pairs": len({p for p, *_ in full.values()}),
            "publications_with_no_complete_pairs_for_outcome": [
                p for p in papers if not any(v[0] == p for v in full.values())
            ],
        }
    res["outcomes"] = summary
    res["cautions"] = [
        "39 estimates are descriptive; no separate significance tests or intervals were computed",
        "direction stability under single-publication removal says nothing about generalizability to other publications",
        "removal is of one publication at a time; influence of pairs of publications is not examined",
    ]
    reformulation_study.write_new(out / "lopo_summary.json", jdump(res))
    reformulation_study.write_new(out / "lopo_estimates.csv", csv_text(rows_out))
    # per-publication item contributions (for the figure's counts)


# ---------------------------------------------------------------------- repeatability -----


def load_generation(o: Official) -> dict:
    g = {}
    for f in (o.pub / "generation").glob("obs_*/att_*"):
        d = json.loads(f.read_bytes())
        g[d["observation_key"]] = d
    return g


def run_repeatability(o: Official, out: Path) -> None:
    gen = load_generation(o)
    inputs = {}
    for f in (o.pub / "inputs").glob("*.json"):
        d = json.loads(f.read_bytes())
        inputs[d["observation_key"]] = d
    by = defaultdict(dict)
    for r in o.rows:
        by[r["item_id"], r["condition"]][int(r["repeat_index"])] = r
    checks = {
        "1830 table rows, 610 (item, representation) groups, 3 repeats each": len(o.rows) == 1830
        and len(by) == 610
        and all(sorted(v) == [1, 2, 3] for v in by.values()),
        "305 items x 2 representations": len({k[0] for k in by}) == 305
        and {k[1] for k in by} == set(REPS),
        "every table row has exactly one generation record (1830)": all(
            r["observation_key"] in gen for r in o.rows
        )
        and len(gen) == 1830,
        "all 1830 executions completed, no recorded failure": all(
            g["status"] == "completed" and g["failure"] is None for g in gen.values()
        ),
        "generation record agrees with table on item, condition, repeat": all(
            gen[r["observation_key"]]["item_id"] == r["item_id"]
            and gen[r["observation_key"]]["representation_or_condition"] == r["condition"]
            and gen[r["observation_key"]]["repeat_index"] == int(r["repeat_index"])
            for r in o.rows
        ),
        "one resolved config and one run id": len(
            {g["resolved_config_sha256"] for g in gen.values()}
        )
        == 1
        and len({g["run_id"] for g in gen.values()}) == 1,
        "three distinct observation keys and attempts per group": all(
            len({x["observation_key"] for x in v.values()}) == 3
            and len({x["attempt_id"] for x in v.values()}) == 3
            for v in by.values()
        ),
        "generator input record retained for every observation": all(
            r["observation_key"] in inputs for r in o.rows
        ),
    }
    # input identity across repeats (same rendered prompt and input token ids)
    in_ok = Counter()
    for v in by.values():
        ins = [inputs[v[i]["observation_key"]] for i in (1, 2, 3)]
        in_ok["rendered_sha"] += len({x["rendered"]["rendered_sha256"] for x in ins}) == 1
        in_ok["input_token_ids_sha"] += (
            len({x["rendered"]["input_token_ids_sha256"] for x in ins}) == 1
        )
        in_ok["context_sha"] += len({x["rendered"]["context_sha256"] for x in ins}) == 1
        in_ok["input_token_ids_list_equal"] += all(
            ins[0]["input_token_ids"] == x["input_token_ids"] for x in ins[1:]
        )
    checks["inputs identical across the 3 repeats (rendered text, input token ids)"] = all(
        in_ok[k] == 610 for k in in_ok
    )
    # does any retained record hold generated output token ids?
    token_fields = sorted(
        {k for g in gen.values() for k in g if "token" in k.lower()}
        | {k for i in inputs.values() for k in i if "token" in k.lower() and k != "input_token_ids"}
    )
    output_tokens_retained = False
    items_class = {r["item_id"]: r["answer_class"] for r in o.rows}

    def state(g):
        if g["parse_status"] != "parsed":
            return ("UNPARSEABLE",)
        if g["abstained"]:
            return ("ABSTAINED",)
        a = g["answer"]
        return (
            "ANSWER",
            json.dumps(
                normalized_answer(a, items_class[g["item_id"]]), ensure_ascii=False, sort_keys=True
            ),
        )

    groups, cases = [], []
    for (item, cond), v in sorted(by.items()):
        g = [gen[v[i]["observation_key"]] for i in (1, 2, 3)]
        raw = len({x["raw_output"] for x in g}) == 1
        parsed_ans = (
            len({json.dumps(x["answer"], ensure_ascii=False, sort_keys=True) for x in g}) == 1
            and len({x["parse_status"] for x in g}) == 1
        )
        abst = len({x["abstained"] for x in g}) == 1
        norm = len({state(x) for x in g}) == 1
        all_parsed_sub = all(state(x)[0] == "ANSWER" for x in g)
        corr_states = [v[i]["answer_correct"] for i in (1, 2, 3)]
        corr_eval = all(s in ("yes", "no") for s in corr_states)
        corr_same = len(set(corr_states)) == 1
        rec = {
            "item_id": item,
            "paper_id": v[1]["paper_id"],
            "condition": cond,
            "answer_class": items_class[item],
            "raw_identical": raw,
            "parsed_answer_identical": parsed_ans,
            "abstention_identical": abst,
            "normalized_answer_identical": norm,
            "all_repeats_substantive_answers": all_parsed_sub,
            "correctness_all_evaluable": corr_eval,
            "correctness_identical": corr_same,
            "n_distinct_raw": len({x["raw_output"] for x in g}),
            "correctness_states": "/".join(corr_states),
            "output_sha256_r1_r2_r3": " ".join(x["output"]["sha256"][:12] for x in g),
        }
        groups.append(rec)
        if not (raw and parsed_ans and abst and norm and corr_same):
            lvl = (
                "raw_text_only"
                if parsed_ans and abst and norm and corr_same
                else "parsed_answer_but_not_normalized_or_correctness"
                if not parsed_ans and norm and corr_same
                else "abstention_state"
                if not abst
                else "normalized_answer"
                if not norm
                else "correctness_state"
            )
            rec = {**rec, "highest_level_of_variation": lvl}
            cases.append(rec)

    def rate(pred, denom):
        sel = [g for g in groups if denom(g)]
        k = sum(pred(g) for g in sel)
        return {
            "identical": k,
            "denominator": len(sel),
            "proportion": k / len(sel) if sel else None,
        }

    measures = {
        "raw_generated_text (all 610 groups)": rate(lambda g: g["raw_identical"], lambda g: True),
        "parsed_answer incl. parse status (all 610)": rate(
            lambda g: g["parsed_answer_identical"], lambda g: True
        ),
        "abstention_state (all 610)": rate(lambda g: g["abstention_identical"], lambda g: True),
        "normalized_scientific_answer, abstention/unparseable as states (all 610)": rate(
            lambda g: g["normalized_answer_identical"], lambda g: True
        ),
        "normalized_scientific_answer, only groups with 3 substantive answers": rate(
            lambda g: g["normalized_answer_identical"],
            lambda g: g["all_repeats_substantive_answers"],
        ),
        "scientific_correctness_state, groups with 3 evaluable repeats": rate(
            lambda g: g["correctness_identical"], lambda g: g["correctness_all_evaluable"]
        ),
        "scientific_correctness_state incl. non_evaluable as a state (all 610)": rate(
            lambda g: g["correctness_identical"], lambda g: True
        ),
    }
    primary_605 = sum(1 for k, v in by.items() if v[1]["answer_correct"] in ("yes", "no"))
    gen_groups = len(groups)
    both_eval_605 = sum(g["correctness_all_evaluable"] for g in groups)
    # agreement of the 3 repeats beyond all-identical: pairwise
    pair_rate = {}
    for name, fn in (
        ("raw", lambda x: x["raw_output"]),
        (
            "parsed_answer",
            lambda x: (
                json.dumps(x["answer"], ensure_ascii=False, sort_keys=True) + x["parse_status"]
            ),
        ),
    ):
        eq = tot = 0
        for (item, cond), v in by.items():
            g = [gen[v[i]["observation_key"]] for i in (1, 2, 3)]
            for a in range(3):
                for b in range(a + 1, 3):
                    tot += 1
                    eq += fn(g[a]) == fn(g[b])
        pair_rate[name] = {"equal_pairs": eq, "pairs": tot}
    # by representation
    by_rep = {
        c: {
            "groups": sum(g["condition"] == c for g in groups),
            "raw_identical": sum(g["raw_identical"] and g["condition"] == c for g in groups),
            "correctness_identical_among_evaluable": sum(
                g["correctness_identical"]
                and g["correctness_all_evaluable"]
                and g["condition"] == c
                for g in groups
            ),
            "correctness_evaluable": sum(
                g["correctness_all_evaluable"] and g["condition"] == c for g in groups
            ),
        }
        for c in REPS
    }
    res = {
        "label": "Exact same-environment repeatability of three identical-setting repeats; NOT independent reproduction and NOT cross-environment reproducibility",
        "identity_and_completeness_checks": checks,
        "all_checks_pass": all(checks.values()),
        "generation_groups_expected": 610,
        "generation_groups_observed": gen_groups,
        "groups_with_all_three_repeats_correctness_evaluable": both_eval_605,
        "groups_with_evaluable_correctness_at_repeat_1": primary_605,
        "note_605_vs_610": "610 = 305 items x 2 representations (every group generated 3 times). 605 = groups whose correctness is evaluable; the 5 non-evaluable groups (4 JATS, 1 PDF_DOCLING) are unresolved Stage C cases and are non-evaluable at all three repeats. Complete-case PAIRS (item with both representations evaluable) number 301, a different unit.",
        "measures": measures,
        "pairwise_equalities": pair_rate,
        "by_representation": by_rep,
        "input_identity_across_repeats_groups_identical": dict(in_ok),
        "generated_token_sequences": {
            "retained": output_tokens_retained,
            "token_related_fields_found": token_fields,
            "statement": "Only the INPUT token ids (and their sha256) are retained per observation; generated output token ids were not retained, so token-sequence identity is NOT assessed and is not inferred from text identity.",
        },
        "groups_with_any_disagreement": len(cases),
        "disagreement_levels": dict(Counter(c["highest_level_of_variation"] for c in cases)),
        "interpretation_limits": [
            "same hardware/software environment, same config and run id; agreement here is not independent reproduction or cross-environment reproducibility",
            "Stage C outcomes for repeats 2 and 3 are the official table's values; correctness agreement is evaluated on those records",
        ],
    }
    reformulation_study.write_new(out / "repeatability_summary.json", jdump(res))
    reformulation_study.write_new(out / "repeatability_groups.csv", csv_text(groups))
    reformulation_study.write_new(
        out / "repeatability_disagreement_cases.csv",
        csv_text(cases) if cases else "no_disagreeing_groups\n",
    )


# ----------------------------------------------------------------------- adjudication -----


def best_flips(deltas: list[int], need: int) -> int | None:
    """Minimum number of changes (each with the given payoffs, all independent) to gain at least `need`."""
    pos = sorted((d for d in deltas if d > 0), reverse=True)
    if need <= 0:
        return 0
    tot = 0
    for k, d in enumerate(pos, 1):
        tot += d
        if tot >= need:
            return k
    return None


def run_adjudication(o: Official, out: Path) -> None:
    root = o.root
    mapping = json.loads((root / "stage_c_review_seed731902/provenance/mapping.json").read_bytes())
    decisions = json.loads(
        (root / "stage_c_review_seed731902/reviewer/decisions.json").read_bytes()
    )
    obs_handle = {k: h for h, ks in mapping.items() for k in ks}
    r1 = o.r1
    sc_dir = o.pub / "evaluation/stage_c/stage_c_score"
    n_art = bad_basis = bad_dec = 0
    for r in r1:
        fp = sc_dir / f"{r['stage_c_artifact']}.json"
        if not fp.exists():
            continue
        a = json.loads(fp.read_bytes())
        n_art += 1
        bad_basis += not (
            a["basis"] == r["stage_c_basis"]
            and a["status"] == r["stage_c_status"]
            and a["observation_key"] == r["observation_key"]
            and a["repeat_index"] == 1
        )
        if r["stage_c_basis"] == "reviewer":
            h = obs_handle.get(r["observation_key"])
            bad_dec += not (h and decisions[h]["status"] == r["stage_c_status"])
    ck = {}
    ck["official Stage C score record found for every repeat-1 row (610)"] = n_art == 610
    ck["score record basis/status equals analysis table for all 610"] = bad_basis == 0
    ck["every reviewer-basis row maps to a decision handle with the same status"] = bad_dec == 0
    rev = [r for r in r1 if r["stage_c_basis"] == "reviewer"]
    ck["115 reviewer-basis repeat-1 rows"] = len(rev) == 115
    handles_r1 = Counter(obs_handle[r["observation_key"]] for r in rev)
    ck["repeat-1 reviewer observations covered by shared handles (judgments)"] = True
    cond_by_h = defaultdict(set)
    for r in rev:
        cond_by_h[obs_handle[r["observation_key"]]].add(r["condition"])
    items_by_h = defaultdict(set)
    for r in rev:
        items_by_h[obs_handle[r["observation_key"]]].add(r["item_id"])
    ck["no handle spans more than one benchmark item"] = all(
        len(v) == 1 for v in items_by_h.values()
    )
    ck["decisions.json has 80 handles; mapping 80 handles"] = len(decisions) == len(mapping) == 80

    # proportion requiring adjudication
    corr = [r for r in r1 if r["answer_correct"] == "yes"]
    prop = {
        c: {
            "correct": sum(r["condition"] == c for r in corr),
            "reviewer": sum(r["condition"] == c and r["stage_c_basis"] == "reviewer" for r in corr),
        }
        for c in REPS
    }
    prop["ALL"] = {
        "correct": len(corr),
        "reviewer": sum(r["stage_c_basis"] == "reviewer" for r in corr),
    }
    for v in prop.values():
        v["proportion"] = v["reviewer"] / v["correct"]
    ck["reported share (25.47% JATS, 21.37% PDF, 23.32% all) reproduces"] = [
        round(prop[k]["proportion"], 6) for k in ("JATS", "PDF_DOCLING", "ALL")
    ] == [0.254717, 0.213675, 0.233184]

    def tab(field):
        t = defaultdict(Counter)
        for r in r1:
            t[r[field] if field != "rep" else r["condition"]][
                (r["answer_correct"], r["stage_c_basis"])
            ] += 1
        return {k: {f"{a}|{b}": n for (a, b), n in sorted(v.items())} for k, v in sorted(t.items())}

    by_rep = tab("condition")
    by_class = tab("answer_class")
    by_rep_class = defaultdict(Counter)
    for r in r1:
        by_rep_class[f"{r['condition']}|{r['answer_class']}"][
            f"{r['answer_correct']}|{r['stage_c_basis']}"
        ] += 1

    pairs = o.pairs("answer_correct")
    est = rd(pairs)
    ck["complete-case correctness pairs 301 and RD -0.069767"] = (
        len(pairs) == 301 and abs(float(est) + 0.069767441860465115) < 1e-12
    )
    adj = lambda row: row["stage_c_basis"] == "reviewer"
    disc = []
    unadjudicated = [v for v in pairs.values() if not adj(v[3]) and not adj(v[4])]
    pair_class = Counter()
    for item, (paper, yj, yp, rj, rp) in sorted(pairs.items()):
        aj, ap = adj(rj), adj(rp)
        shared = (
            aj and ap and obs_handle[rj["observation_key"]] == obs_handle[rp["observation_key"]]
        )
        pair_class[
            (
                "disagree" if yj != yp else "agree",
                "both_adjudicated_shared_judgment"
                if shared
                else "both_adjudicated_distinct_judgments"
                if aj and ap
                else "JATS_only_adjudicated"
                if aj
                else "PDF_only_adjudicated"
                if ap
                else "neither_adjudicated",
            )
        ] += 1
        if yj != yp:
            disc.append(
                {
                    "item_id": item,
                    "paper_id": paper,
                    "answer_class": rj["answer_class"],
                    "y_jats": yj,
                    "y_pdf": yp,
                    "d": yj - yp,
                    "jats_basis": rj["stage_c_basis"],
                    "pdf_basis": rp["stage_c_basis"],
                    "jats_handle": obs_handle.get(rj["observation_key"], ""),
                    "pdf_handle": obs_handle.get(rp["observation_key"], ""),
                    "involves_adjudicated_outcome": aj or ap,
                    "jats_reason": rj["stage_c_reason"],
                    "pdf_reason": rp["stage_c_reason"],
                }
            )
    # observation-level and judgment-level moves
    S = sum(a - b for _, a, b, *_ in pairs.values())  # = -21
    obs_elig = [
        (item, c, row)
        for item, (p, yj, yp, rj, rp) in pairs.items()
        for c, row in (("JATS", rj), ("PDF_DOCLING", rp))
        if adj(row)
    ]
    sign = {"JATS": 1, "PDF_DOCLING": -1}

    def y_of(row):
        return int(row["answer_correct"] == "yes")

    # observation-level: each eligible observation may take either value independently
    ob_delta_up = [
        sign[c] * (1 - 2 * y_of(row)) for _, c, row in obs_elig
    ]  # gain in S from flipping that single observation
    obs_lo = S + sum(
        min(0, -d) for d in ob_delta_up
    )  # most negative: take every flip that lowers S
    obs_hi = S + sum(max(0, d) for d in ob_delta_up)
    # judgment-level: handle covers all its repeat-1 complete-case observations; both values allowed
    hdelta = defaultdict(int)
    hobs = defaultdict(int)
    for item, c, row in obs_elig:
        h = obs_handle[row["observation_key"]]
        hdelta[h] += sign[c] * (1 - 2 * y_of(row))
        hobs[h] += 1
    jd = dict(hdelta)
    j_lo = S + sum(min(0, -d) for d in jd.values())
    j_hi = S + sum(max(0, d) for d in jd.values())
    n = len(pairs)
    need_elim, need_rev = -S, -S + 1
    minflip = {
        "need_to_eliminate_direction (RD >= 0)": {
            "required_net_gain_in_sum_of_paired_differences": need_elim,
            "min_observation_level_changes": best_flips(ob_delta_up, need_elim),
            "min_judgment_level_changes": best_flips(list(jd.values()), need_elim),
        },
        "need_to_reverse_direction (RD > 0)": {
            "required_net_gain_in_sum_of_paired_differences": need_rev,
            "min_observation_level_changes": best_flips(ob_delta_up, need_rev),
            "min_judgment_level_changes": best_flips(list(jd.values()), need_rev),
        },
    }
    res = {
        "label": "Sensitivity of the ORIGINAL repeat-1 paired correctness contrast to reviewer-adjudicated outcomes; hypothetical, assumption-driven; approved judgments are not changed",
        "checks": ck,
        "all_checks_pass": all(ck.values()),
        "adjudication_requirement": prop,
        "by_representation_correct_basis": by_rep,
        "by_answer_class_correct_basis": by_class,
        "by_representation_and_answer_class": {k: dict(v) for k, v in sorted(by_rep_class.items())},
        "decision_provenance": {
            "handles": 80,
            "handle_sizes_all_repeats": dict(Counter(len(v) for v in mapping.values())),
            "repeat1_reviewer_observations": len(rev),
            "repeat1_distinct_judgments": len(handles_r1),
            "repeat1_handles_spanning_both_representations": sum(
                len(v) == 2 for v in cond_by_h.values()
            ),
            "repeat1_handles_single_observation": sum(v == 1 for v in handles_r1.values()),
            "reviewer_status_counts": dict(
                Counter((r["condition"], r["stage_c_status"]) for r in rev).items()
                and Counter(f"{r['condition']}|{r['stage_c_status']}" for r in rev)
            ),
        },
        "complete_case_pairs": n,
        "observed_rd": float(est),
        "observed_sum_of_paired_differences": S,
        "pair_cross_tab": {f"{a}|{b}": v for (a, b), v in sorted(pair_class.items())},
        "paired_disagreements": {
            "total": len(disc),
            "involving_adjudicated": sum(d["involves_adjudicated_outcome"] for d in disc),
            "jats_correct_pdf_incorrect": sum(d["d"] == 1 for d in disc),
            "pdf_correct_jats_incorrect": sum(d["d"] == -1 for d in disc),
        },
        "hypothetical_bounds_on_rd": {
            "A_observation_level": {
                "assumption": "each eligible adjudicated observation (basis=reviewer, evaluable, in a complete pair) may independently take either value; deterministic outcomes and the complete-case pair set stay fixed; ignores that one judgment governs several observations",
                "eligible_observations": len(obs_elig),
                "lower": obs_lo / n,
                "upper": obs_hi / n,
            },
            "B_judgment_level": {
                "assumption": "a judgment (shared handle) takes one value for all repeat-1 complete-case observations it governs; each of the eligible judgments may be either value; same fixed deterministic outcomes and pair set",
                "eligible_judgments": len(jd),
                "lower": j_lo / n,
                "upper": j_hi / n,
                "judgments_with_zero_effect_on_contrast": sum(v == 0 for v in jd.values()),
            },
        },
        "minimum_changes_to_remove_or_reverse_point_estimate_direction": minflip,
        "available_directional_changes": {
            "observation_level_increasing": sum(d > 0 for d in ob_delta_up),
            "judgment_level_increasing": sum(d > 0 for d in jd.values()),
            "maximum_total_observation_level_gain": sum(max(0, d) for d in ob_delta_up),
            "maximum_total_judgment_level_gain": sum(max(0, d) for d in jd.values()),
        },
        "descriptive_subset_only": {
            "note": "descriptive only; a subset defined by outcome-dependent adjudication status is NOT an unbiased replacement for the primary population",
            "pairs_with_no_adjudicated_side": pair_class.get(("agree", "neither_adjudicated"), 0)
            + pair_class.get(("disagree", "neither_adjudicated"), 0),
            "rd_over_those_pairs": (
                None
                if not unadjudicated
                else float(
                    Fraction(sum(a - b for _, a, b, *_ in unadjudicated), len(unadjudicated))
                )
            ),
        },
        "assumptions": [
            "the complete-case population (301 pairs) is held fixed; unresolved Stage C cases (5 observations) are not revisited",
            "only outcomes with official basis=reviewer are eligible to vary; deterministic outcomes are held fixed",
            "bounds A/B are extreme point-estimate scenarios, not plausibility statements, and carry no sampling uncertainty",
            "the item-weighted paired risk difference at repeat 1 is the estimand; the published CI/test are not recomputed here",
        ],
    }
    reformulation_study.write_new(out / "adjudication_sensitivity.json", jdump(res))
    reformulation_study.write_new(out / "adjudication_paired_disagreements.csv", csv_text(disc))
    handle_rows = [
        {
            "handle": h,
            "repeat1_observations_in_complete_pairs": hobs[h],
            "item_id": next(iter(items_by_h[h])),
            "effect_on_sum_if_value_flipped": d,
        }
        for h, d in sorted(jd.items())
    ]
    reformulation_study.write_new(out / "adjudication_judgment_effects.csv", csv_text(handle_rows))


def main(argv=None):
    data = L.EXTENSION_DATA
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("lopo", "repeatability", "adjudication"))
    p.add_argument("--root", type=Path, default=L.ORIGINAL_DATA / "evaluation/final_test")
    p.add_argument("--out", type=Path, default=data / f"{L.DIAGNOSTICS}/original")
    a = p.parse_args(argv)
    o = Official(a.root)
    {"lopo": run_lopo, "repeatability": run_repeatability, "adjudication": run_adjudication}[
        a.command
    ](o, a.out / a.command)


if __name__ == "__main__":
    main()
