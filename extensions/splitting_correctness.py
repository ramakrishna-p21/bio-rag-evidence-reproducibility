"""Answer correctness of the oversized-paragraph splitting intervention. Exploratory and post hoc.

    python extensions/splitting_correctness.py score   --package DIR --outputs DIR --out FRESH_DIR
    python extensions/splitting_correctness.py analyse --scored DIR [--decisions CSV ...]
        [--resolutions CSV] --out FRESH_DIR

`score` re-checks the returned run and its computational controls, applies the frozen Stage C rules
(`reformulation_study.evaluate_one`), reuses historical judgments only under the exact decision key, holds
disagreeing history, and writes masked packets for the rest. `analyse` follows the frozen analysis
specification. No judgment is made here.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import deferred_correctness
import deferred_correctness_prepare
import locations as L
import reformulation_study
import splitting_answers as answers
import splitting_delivery
import splitting_intervention
from review_packets import csv_text

from biorag_repro.core.hashing import sha256_bytes, sha256_file
from biorag_repro.evaluation.answer_scoring import score_answer
from biorag_repro.generation.parsing import parse_output

REPS = reformulation_study.REPRESENTATIONS
STATES = ("correct", "incorrect", "non_evaluable", "missing")
KINDS = (
    "recovered",
    "newly_incorrect",
    "unchanged_correct",
    "unchanged_incorrect",
    "unresolved_transition",
    "missing_transition",
)
BINARY = {"correct": 1, "incorrect": 0}
WHEEL_SHA256 = "7bd4a95571adadfc271746fa146a4bcfd89c0cf731e49c3d1ad863290adbe8ae"
ENVIRONMENT_LOCK_SHA256 = "db728642a012f612450a88c15859e8b9908cfa27a44b0023ee57a2df269eaeae"
EXPERIMENT = deferred_correctness.DATA / "splitting_answers"
BATCH_SIZE = 50
EXCLUDED = deferred_correctness_prepare.SOURCE_INCONSISTENCY_ITEM
require = answers.require


def paths() -> dict[str, Path]:
    data = deferred_correctness.DATA
    return {
        "intervention": data / f"{L.SPLITTING}",
        "base_package": data / "production/colab/package",
        "request": splitting_intervention.CONTEXTS.parent / "request_cfa2ac0_evaluate.json",
        "wheel": L.RANK_BM25_WHEEL,
        "delivery": data
        / f"{L.SPLITTING}/closure/integrated/intervention_stage_b_integrated_610.csv",
        "deferred": data / f"{L.DEFERRED}/closure_stage_c/final",
        "reformulation": data / f"{L.REFORMULATION}",
        "rubric": data / f"{L.DEFERRED}/stage_c_review/batch_01/RUBRIC.md",
    }


# ---- history and labels ----------------------------------------------------------------------


def settle(past: list[dict]) -> tuple[str, str]:
    """(basis, status) for one exact decision key. Disagreement is never resolved here."""
    if len({h["status"] for h in past}) > 1:
        return "held_conflict", ""
    if any(h["eligible"] for h in past):
        return "reused_judgment", past[0]["status"]
    return "new_review", ""


def evaluate(item, result: dict, history: dict[str, list]) -> dict:
    status, reason, group = reformulation_study.evaluate_one(item, result)
    if not group:
        basis = "operational_failure" if status == "missing" else "deterministic"
        return {"status": status, "basis": basis, "reason": reason, "group": ""}
    basis, status = settle(history.get(group, []))
    return {"status": status, "basis": basis, "reason": reason, "group": group}


def confirmatory_history(items) -> dict[str, list]:
    out = defaultdict(list)
    for h in deferred_correctness.confirmatory_history(items).values():
        out[h["group"]].append(
            {
                "source": f"confirmatory {h['handle']}",
                "status": h["status"],
                "rationale": h["rationale"],
                "eligible": True,
            }
        )
    return out


def history_sources(items) -> dict[str, list]:
    """Every approved Stage C judgment, by exact decision key."""
    p = paths()
    for root in (p["deferred"], p["reformulation"]):
        for line in (root / "SHA256SUMS").read_text().splitlines():
            digest, name = line.split(maxsplit=1)
            require(sha256_file(root / name.strip().lstrip("*")) == digest, f"history file {name}")
    out = confirmatory_history(items)
    for r in reformulation_study.read_csv(p["deferred"] / "integrated_decisions.csv"):
        out[r["decision_key"]].append(
            {
                "source": f"deferred {r['packet_id']}",
                "status": r["effective_status"],
                "rationale": r["resolution_or_amendment_rationale"]
                or r["approved_stage_c_rationale"],
                "eligible": True,
            }
        )
    package = answers.load(deferred_correctness.DATA / "production/contexts_production.json")
    question = {(r["ext_id"], r["condition"]): r["question"] for r in package["records"]}
    frozen = set()
    for r in reformulation_study.read_csv(p["reformulation"] / "final_observations.csv"):
        if (
            r["stage_c_group"]
            and question[r["ext_id"], r["condition"]] == items[r["item_id"]].question
        ):
            frozen.add(r["stage_c_group"])
    for r in reformulation_study.read_csv(p["reformulation"] / "combined_decisions.csv"):
        if r["stage"] == "C":
            out[r["group"]].append(
                {
                    "source": f"reformulation {r['packet_id']}",
                    "status": r["status"],
                    "rationale": r["rationale"],
                    "eligible": r["group"] in frozen,
                }
            )
    return out


def published_original() -> dict[tuple, dict]:
    """(item, representation) -> the published confirmatory repeat-1 row, as published."""
    table = {
        (r["item_id"], r["condition"]): r
        for r in reformulation_study.read_csv(splitting_intervention.TABLE)
        if r["matrix_arm"] == "confirmatory" and r["repeat_index"] == "1"
    }
    require(len(table) == 610, "610 published repeat-1 rows")
    return table


def reproduce_original(original: dict) -> dict:
    """The scoring and exact-key path must reproduce all 610 published repeat-1 statuses."""
    _, items = deferred_correctness.load_items()
    history = confirmatory_history(items)
    table = published_original()
    differ = [
        k
        for k, o in original.items()
        if evaluate(items[k[0]], o["result"], history)["status"] != table[k]["stage_c_status"]
        or table[k]["observation_key"] != o["result"]["observation_key"]
    ]
    require(not differ, f"published statuses not reproduced: {differ[:3]}")
    return {
        "reproduced": len(original),
        "published_table_sha256": sha256_file(splitting_intervention.TABLE),
    }


# ---- score: returned run, controls, reuse, packets -------------------------------------------


RUNNER_LAYOUTS = ("extension/generate.py", "extensions/generate_answers.py")  # original, current


def package_runner_sha256(package: Path) -> str:
    """Hash of the generation runner the package manifest lists, in either package layout.

    Exactly one layout must be present, listed in the package manifest and match its digest.
    """
    manifest = {}
    for line in (package / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        manifest[name.strip().lstrip("*").removeprefix("./")] = digest
    found = [name for name in RUNNER_LAYOUTS if (package / name).is_file() or name in manifest]
    require(len(found) == 1, f"package runner: expected exactly one layout, found {found}")
    (name,) = found
    require(name in manifest, f"package runner {name} is not in the package manifest")
    actual = sha256_file(package / name)
    require(actual == manifest[name], f"package runner {name} does not match the manifest")
    return actual


def returned_results(package: Path, outputs: Path) -> dict[str, dict]:
    """Observation key -> stored result or None (operational failure), after identity checks."""
    inputs = package / "inputs"
    identity = answers.load(inputs / "identity.json")
    expected = answers.load(inputs / "expected_inputs.json")
    verified = sorted(outputs.glob("environment/*/verification.json"))
    require(
        verified and answers.load(verified[-1])["outcome"] == "matches_approved_lock",
        "environment verification",
    )
    runner_sha256 = package_runner_sha256(package)
    found: dict[str, dict] = {}
    runs = []
    for name in answers.SETS:
        folder = outputs / name
        run = answers.load(folder / "run.json")
        runs.append(run)
        require(
            run["contexts_sha256"] == sha256_file(inputs / f"contexts_{name}.json")
            and run["config_sha256"] == identity["generator"]["config_sha256"]
            and run["extension_runner_sha256"] == runner_sha256
            and run["environment"]["device"] == "NVIDIA L4",
            f"{name}: run identity",
        )
        records = answers.load(inputs / f"contexts_{name}.json")["records"]
        planned = answers.generate_answers.plan(records, identity["generator"]["config_sha256"])
        present = {p.stem for p in (folder / "results").glob("*.json")}
        require(present <= set(planned), f"{name}: unplanned results")
        require(not answers.blocked_failures(folder), f"{name}: non-retryable failures")
        for key, record in planned.items():
            if key not in present:
                tries = len(list(folder.glob(f"failures/{key}.*.json")))
                require(
                    tries >= answers.generate_answers.MAX_ATTEMPTS, f"{name}: {key} is not complete"
                )
                found[key] = None
                continue
            r = answers.load(folder / f"results/{key}.json")
            parsed = parse_output(r["raw"], "short_answer_json_v1")
            require(
                r["observation_key"] == key
                and r["status"] == "completed"
                and r["context_sha256"] == record["context_sha256"]
                and all(r[f] == v for f, v in expected[key].items())
                and (r["parse_status"], r["abstained"]) == (parsed.parse_status, parsed.abstained)
                and answers.same(r["answer"], parsed.answer),
                f"result {key}",
            )
            found[key] = r
    require(
        runs[0]["environment"] == runs[1]["environment"]
        and runs[0]["model_snapshot"]["manifest_sha256"]
        == identity["generator"]["model_manifest_sha256"]
        == runs[1]["model_snapshot"]["manifest_sha256"],
        "one environment and model",
    )
    require(len(found) == len(expected) == 610, "610 observations accounted for")
    return found


def review_case(item, raw: dict, group: str, results: list[dict], keys: list[str]) -> dict:
    verdict = score_answer(item.gold, results[0]["answer"], reformulation_study.SCORING_RULES)
    responses = sorted(
        {
            json.dumps(
                {
                    "raw": r["raw"],
                    "parsed_answer": r["answer"],
                    "parse_status": r["parse_status"],
                    "abstained": r["abstained"],
                },
                ensure_ascii=False,
                sort_keys=True,
            )
            for r in results
        }
    )
    refs = dict.fromkeys(r["source_text"] for side in ("jats_refs", "pdf_refs") for r in raw[side])
    return {
        "group": group,
        "item_id": item.item_id,
        "observations": keys,
        "question": item.question,
        "answer_class": item.answer_class,
        "gold": item.gold.model_dump(mode="json"),
        "references": list(refs),
        "automatic_reason": verdict.reason,
        "automatic_detail": verdict.detail,
        "interpreted": list(verdict.interpreted),
        "responses": [json.loads(x) for x in responses],
    }


def write_packets(out: Path, cases: list[dict], rubric: str) -> int:
    """Masked batches in the established case layout; the key is written apart."""
    reviewer, keys = out / "review", out / "key_unmasked_DO_NOT_UPLOAD"
    key_rows, n = [], 0
    for b, batch in (
        enumerate(deferred_correctness_prepare.batches(cases, BATCH_SIZE), 1) if cases else ()
    ):
        folder = reviewer / f"batch_{b:02d}"
        body, template = [f"# Stage C correctness review, batch {b:02d}", ""], []
        for e in batch:
            n += 1
            packet = f"SC-{n:04d}"
            body.append(deferred_correctness_prepare.render_case(packet, e))
            template.append(
                {"packet_id": packet, "group": e["group"], "status": "", "rationale": ""}
            )
            key_rows.append(
                {
                    "packet_id": packet,
                    "group": e["group"],
                    "item_id": e["item_id"],
                    "observation_keys": " ".join(e["observations"]),
                }
            )
        files = {
            "cases.md": "\n".join(body),
            "decisions_template.csv": csv_text(template),
            "RUBRIC.md": rubric,
        }
        leak = deferred_correctness_prepare.LEAKS.search(
            files["cases.md"] + files["decisions_template.csv"]
        )
        require(not leak, f"packet identifier leak {leak.group(0) if leak else ''}")
        for name, text in files.items():
            reformulation_study.write_new(folder / name, text)
        reformulation_study.write_new(
            folder / "MANIFEST.sha256", "".join(f"{sha256_file(folder / f)}  {f}\n" for f in files)
        )
    if key_rows:
        reformulation_study.write_new(keys / "review_key.csv", csv_text(key_rows))
    return n


def conflict_packets(out: Path, cases: list[dict], history: dict) -> None:
    lines = [
        "# Stage C historical judgment conflicts",
        "",
        "One exact decision key carries different approved statuses. Choose the status for the",
        "cases below (`correct`, `incorrect` or `non_evaluable`) with a rationale. No historical",
        "record changes. No arm, representation or count is shown.",
        "",
    ]
    template = []
    for n, e in enumerate(sorted(cases, key=lambda e: sha256_bytes(e["group"].encode())), 1):
        packet = f"SK-{n:04d}"
        lines += [
            deferred_correctness_prepare.render_case(packet, e),
            "**Historical decisions:**",
            "",
        ]
        lines += [
            f"- `{h['status']}` ({h['source'].split()[0]}): {h['rationale']}"
            for h in history[e["group"]]
        ]
        lines.append("")
        template.append({"packet_id": packet, "group": e["group"], "status": "", "rationale": ""})
    reformulation_study.write_new(out / "conflicts/cases.md", "\n".join(lines))
    reformulation_study.write_new(out / "conflicts/resolutions_template.csv", csv_text(template))


def score(args) -> None:
    require(not args.out.exists(), "choose a fresh output directory")
    answers.check_package(args.package)
    inputs = args.package / "inputs"
    baseline = answers.load(inputs / "control_baseline.json")
    gate = answers.compare_controls(baseline, args.outputs / "controls/results")
    if not gate["passed"]:
        reformulation_study.write_new(
            args.out / "control_gate.json", reformulation_study.dump(gate)
        )
        raise SystemExit("CONTROL GATE FAILED: no scientific scoring. Report the discrepancy.")
    results = returned_results(args.package, args.outputs)
    raw, items = deferred_correctness.load_items()
    history = history_sources(items)
    index = answers.load(inputs / "observations.json")
    require({r["observation_key"] for r in index} == set(results), "observation index")
    rows = []
    for r in index:
        result = results[r["observation_key"]]
        value = evaluate(items[r["item_id"]], result, history)
        past = history.get(value["group"], [])
        rows.append(
            {
                **r,
                **value,
                "history": "; ".join(
                    f"{h['source']}={h['status']}{'' if h['eligible'] else ' (other wordings only)'}"
                    for h in past
                ),
                "raw_sha256": sha256_bytes(result["raw"].encode()) if result else "",
            }
        )
    cases = {}
    for basis in ("new_review", "held_conflict"):
        by_group: dict[str, list] = defaultdict(list)
        for r in rows:
            if r["basis"] == basis:
                by_group[r["group"]].append(r["observation_key"])
        item_of = {r["group"]: r["item_id"] for r in rows if r["basis"] == basis}
        cases[basis] = [
            review_case(items[item_of[g]], raw[item_of[g]], g, [results[k] for k in keys], keys)
            for g, keys in sorted(by_group.items())
        ]
    reformulation_study.write_new(args.out / "control_gate.json", reformulation_study.dump(gate))
    reformulation_study.write_new(
        args.out / "key_unmasked_DO_NOT_UPLOAD/observations.csv", csv_text(rows)
    )
    packets = write_packets(args.out, cases["new_review"], paths()["rubric"].read_text("utf-8"))
    if cases["held_conflict"]:
        conflict_packets(args.out, cases["held_conflict"], history)
    summary = {
        "observations": len(rows),
        "by_basis": dict(Counter(r["basis"] for r in rows)),
        "new_review_packets": packets,
        "held_conflicts": len(cases["held_conflict"]),
        "package_identity_sha256": sha256_file(inputs / "identity.json"),
        "observations_sha256": sha256_file(
            args.out / "key_unmasked_DO_NOT_UPLOAD/observations.csv"
        ),
    }
    reformulation_study.write_new(args.out / "summary.json", reformulation_study.dump(summary))
    print(json.dumps(summary, indent=2))


# ---- analysis --------------------------------------------------------------------------------


def apply_decisions(rows: list[dict], decisions: list[dict], resolutions: list[dict]) -> list[dict]:
    """Rows with researcher statuses. Every open group is covered exactly once; nothing else."""
    out = [{**r, "packet_id": "", "decision_rationale": ""} for r in rows]
    for basis, entries, final in (
        ("new_review", decisions, "researcher_decision"),
        ("held_conflict", resolutions, "researcher_conflict_resolution"),
    ):
        given = {e["group"]: e for e in entries}
        wanted = {r["group"] for r in out if r["basis"] == basis}
        require(
            len(given) == len(entries) and set(given) == wanted,
            f"{basis}: {len(wanted - set(given))} groups undecided, "
            f"{len(set(given) - wanted)} unknown, or repeated",
        )
        for e in entries:
            require(
                e["status"] in STATES[:3] and e["rationale"].strip(),
                f"{e['packet_id']}: status and rationale",
            )
        for r in out:
            if r["basis"] == basis:
                entry = given[r["group"]]
                r["status"], r["basis"] = entry["status"], final
                r["packet_id"], r["decision_rationale"] = entry["packet_id"], entry["rationale"]
    require(all(r["status"] in STATES for r in out), "every observation has a state")
    return out


def transition(before: str, after: str) -> str:
    if "missing" in (before, after):
        return "missing_transition"
    if "non_evaluable" in (before, after):
        return "unresolved_transition"
    return {
        ("incorrect", "correct"): "recovered",
        ("correct", "incorrect"): "newly_incorrect",
        ("correct", "correct"): "unchanged_correct",
        ("incorrect", "incorrect"): "unchanged_incorrect",
    }[before, after]


def value(row: dict, when: str):
    """1, 0, or the name of an unknown; an identical answer is the same unknown at both times."""
    status = row[f"{when}_status"]
    if status in BINARY:
        return BINARY[status]
    return f"{row['item_id']}/{row['representation']}/{'shared' if row['shared'] else when}"


def estimate(groups: list[list[tuple]], coefficients: list) -> dict:
    """groups: per question, [(row, when), ...]. Missing observations are excluded and counted."""
    kept = [g for g in groups if all(r[f"{w}_status"] != "missing" for r, w in g)]
    if not kept:
        return {"planned": len(groups), "excluded_missing": len(groups), "complete": 0}
    data = [(g[0][0]["paper_id"], [value(r, w) for r, w in g]) for g in kept]
    unresolved = sum(any(r[f"{w}_status"] == "non_evaluable" for r, w in g) for g in kept)
    return {
        **splitting_delivery.estimate(data, coefficients),
        "planned": len(groups),
        "excluded_missing": len(groups) - len(kept),
        "excluded_unresolved": unresolved,
    }


def analyse_rows(rows: list[dict]) -> dict:
    """One population. rows: item x representation with original and intervention states."""
    both = ("original", "intervention")
    out: dict = {
        k: []
        for k in (
            "rates",
            "within",
            "transitions",
            "contrast",
            "delivery_by_correctness",
            "correctness_by_delivery",
        )
    }
    for rep in REPS:
        mine = [r for r in rows if r["representation"] == rep]
        paired = [r for r in mine if all(r[f"{w}_status"] in BINARY for w in both)]
        for population, group in (("marginal", mine), ("paired_complete", paired)):
            for when in both:
                counts = Counter(r[f"{when}_status"] for r in group)
                out["rates"].append(
                    {
                        "representation": rep,
                        "population": population,
                        "condition": when,
                        **{s: counts[s] for s in STATES},
                        **estimate([[(r, when)] for r in group], [1]),
                    }
                )
        out["within"].append(
            {
                "representation": rep,
                **estimate([[(r, "original"), (r, "intervention")] for r in mine], [-1, 1]),
            }
        )
        for subset, group in (
            ("all", mine),
            ("input_changed", [r for r in mine if r["input_changed"]]),
            ("input_identical", [r for r in mine if not r["input_changed"]]),
        ):
            kinds = Counter(
                transition(r["original_status"], r["intervention_status"]) for r in group
            )
            table = Counter((r["original_status"], r["intervention_status"]) for r in group)
            out["transitions"].append(
                {
                    "representation": rep,
                    "subset": subset,
                    "n": len(group),
                    **{k: kinds[k] for k in KINDS},
                    **{f"{a}_to_{b}": table[a, b] for a in STATES for b in STATES},
                }
            )
        cross = Counter(
            (
                splitting_delivery.transition(r["original_delivery"], r["intervention_delivery"]),
                transition(r["original_status"], r["intervention_status"]),
            )
            for r in mine
        )
        for kind in splitting_delivery.KINDS:
            out["delivery_by_correctness"].append(
                {
                    "representation": rep,
                    "delivery_transition": kind,
                    **{k: cross[kind, k] for k in KINDS},
                }
            )
        for when in both:
            for delivery in ("delivered", "not_delivered", "unresolved"):
                counts = Counter(
                    r[f"{when}_status"] for r in mine if r[f"{when}_delivery"] == delivery
                )
                out["correctness_by_delivery"].append(
                    {
                        "representation": rep,
                        "condition": when,
                        "delivery": delivery,
                        **{s: counts[s] for s in STATES},
                    }
                )
    questions = [(a, b) for _, a, b in splitting_delivery.pairs(rows)]
    four = [q for q in questions if all(r[f"{w}_status"] in BINARY for r in q for w in both)]
    for when in both:
        for population, group in (("own_pairs", questions), ("four_cell_set", four)):
            out["contrast"].append(
                {
                    "estimand": f"JATS minus PDF_DOCLING, {when}",
                    "population": population,
                    **estimate([[(a, when), (b, when)] for a, b in group], [1, -1]),
                }
            )
    out["contrast"].append(
        {
            "estimand": "change (intervention minus original)",
            "population": "four_cell",
            **estimate([[(r, w) for w in both for r in q] for q in questions], [-1, 1, 1, -1]),
        }
    )
    return out


def joined(rows: list[dict]) -> list[dict]:
    """Scored intervention observations beside published original labels and final delivery."""
    original = published_original()
    delivery = {
        (r["item_id"], r["representation"]): r
        for r in reformulation_study.read_csv(paths()["delivery"])
    }
    out = []
    for r in rows:
        key = (r["item_id"], r["representation"])
        o, d = original[key], delivery[key]
        require(
            o["observation_key"] == r["original_observation_key"]
            and o["paper_id"] == r["paper_id"] == d["paper_id"],
            f"join {key}",
        )
        changed = r["input_set"] == "changed"
        require(changed == (d["context_changed"] == "True"), f"input change flag {key}")
        out.append(
            {
                **{k: r[k] for k in ("item_id", "paper_id", "representation")},
                "input_changed": changed,
                "original_status": o["stage_c_status"],
                "intervention_status": r["status"],
                "intervention_basis": r["basis"],
                "shared": r["shared"],
                "original_delivery": d["baseline_status"],
                "intervention_delivery": d["intervention_status"],
            }
        )
    require(len(out) == 610, "610 joined observations")
    return out


def mark_shared(rows: list[dict], items, original_raw: dict) -> None:
    """Same answer identity (decision key, or byte-identical response) at both times."""
    for r in rows:
        old = original_raw[r["original_observation_key"]]
        group = reformulation_study.evaluate_one(items[r["item_id"]], old)[2]
        r["shared"] = bool(group and group == r["group"]) or (
            r["raw_sha256"] == sha256_bytes(old["raw_output"].encode())
        )


def analyse(args) -> None:
    require(not args.out.exists(), "choose a fresh output directory")
    summary = answers.load(args.scored / "summary.json")
    path = args.scored / "key_unmasked_DO_NOT_UPLOAD/observations.csv"
    require(sha256_file(path) == summary["observations_sha256"], "scored observations unchanged")
    decisions = [r for p in args.decisions or [] for r in reformulation_study.read_csv(p)]
    resolutions = reformulation_study.read_csv(args.resolutions) if args.resolutions else []
    rows = apply_decisions(reformulation_study.read_csv(path), decisions, resolutions)
    _, items = deferred_correctness.load_items()
    batch = Path(answers.load(paths()["request"])["batch"])
    old = {}
    for p in batch.glob("results/*.json"):
        v = answers.load(p)["generation_result"]
        if v["matrix_arm"] == "confirmatory" and v["repeat_index"] == 1:
            old[v["observation_key"]] = v
    mark_shared(rows, items, old)
    data = joined(rows)
    stats = {
        "primary": analyse_rows(data),
        "excluding_source_inconsistent_item": analyse_rows(
            [r for r in data if r["item_id"] != EXCLUDED]
        ),
    }
    reformulation_study.write_new(args.out / "integrated_observations.csv", csv_text(rows))
    reformulation_study.write_new(args.out / "observations_joined.csv", csv_text(data))
    for scenario, tables in stats.items():
        for name, table in tables.items():
            columns = list(dict.fromkeys(k for r in table for k in r))
            reformulation_study.write_new(
                args.out / scenario / f"{name}.csv",
                csv_text([{c: r.get(c, "") for c in columns} for r in table]),
            )
    reformulation_study.write_new(
        args.out / "statistics.json",
        reformulation_study.dump(
            {
                "status": "exploratory, post hoc; not confirmatory",
                "inputs": {
                    "scored": summary,
                    "decisions": {
                        str(p): sha256_file(p)
                        for p in [
                            *(args.decisions or []),
                            *([args.resolutions] if args.resolutions else []),
                        ]
                    },
                    "published_table_sha256": sha256_file(splitting_intervention.TABLE),
                    "delivery_sha256": sha256_file(paths()["delivery"]),
                },
                "excluded_item": EXCLUDED,
                **stats,
            }
        ),
    )


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("score")
    s.set_defaults(function=score)
    for flag in ("package", "outputs", "out"):
        s.add_argument(f"--{flag}", type=Path, required=True)
    a = sub.add_parser("analyse")
    a.set_defaults(function=analyse)
    a.add_argument("--scored", type=Path, required=True)
    a.add_argument("--decisions", type=Path, nargs="*")
    a.add_argument("--resolutions", type=Path)
    a.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    args.function(args)


if __name__ == "__main__":
    main()
