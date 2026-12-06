"""Deferred-arm answer correctness: validate the approved deferred Stage C decisions, check them against history, integrate
and analyse. No scientific judgment is made or changed here.

    python extensions/deferred_correctness.py check     --package ZIP --work EMPTY_DIR
    python extensions/deferred_correctness.py integrate --work DIR [--resolutions CSV]
    python extensions/deferred_correctness.py finalize  --work EMPTY_DIR

`integrate` holds every group whose exact decision key carries a different historical decision until
the researcher resolves it. Without `--resolutions` the results are provisional and report both
treatments of the held groups; with it they are written to `final/`. All outputs are write-once.
"""

import argparse
import json
import random
import re
import subprocess
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import deferred_arms
import locations as L
import reformulation_study
from review_packets import csv_text, reference

from biorag_repro.benchmark.models import BenchmarkItem
from biorag_repro.core.hashing import sha256_file
from biorag_repro.evaluation.answer_scoring import normalize_text

DATA = L.EXTENSION_DATA
RD = L.ORIGINAL_DATA
LEDGER = L.DECISION_LEDGER
DEFERRED_DIR = DATA / f"{L.DEFERRED}"
OUT = DEFERRED_DIR / "closure_stage_c"
FINAL = RD / "evaluation/final_test"
PUBLISHED = FINAL / "stage_a_published_seed20261124"
HISTORY = FINAL / "stage_c_review_seed731902"
CONTEXTS = FINAL / "stage_b_inputs_seed731902"
ITEMS = RD / "benchmark/releases/benchmark_v1/items.jsonl"
BATCH = DATA / f"{L.DEFERRED_BATCH}/batch_extract/run_cb6ff67181325a2fa13575029f8b1912"

PACKAGE_SHA = "6e4056388848117fcbf4787e4e554e88707e0269590a83da467e894a25055184"
CONFLICT_SHA = "234a0af62ce56935d669cd107acde0d1cf8f9cba2396a91468900f3f2481ebed"
FINAL_SHA = "61b6bdbaee9566cd0c748343b29143c2d9a793918a33614b35f96d18b216aedd"
AUTH_SHA = "c08fbf84b514b0212323e5d3a05a641ae22962ecc480b8bd1628a47c2a2766a9"
SOURCE_ITEM = "q_fc2db90385b5416c827a24bb9313f8d2"
RESOLUTIONS = ("carry_historical", "apply_deferred_judgment")
SEED, RESAMPLES = 1572911995, 10_000
REPS = reformulation_study.REPRESENTATIONS
OPEN = ("dense_robustness", "chunk_robustness", "scope_robustness")
BINARY = {"correct": 1, "incorrect": 0}


# ---- pure helpers (tested) -------------------------------------------------------------------


def private() -> dict:
    """Case-specific identities of the retained approvals (private expectations, pinned by hash)."""
    return L.expectations("deferred_correctness")


def collisions(history: dict[str, list], decided: dict[str, str]) -> list[tuple]:
    """(group, historical (label, status) pairs, new status) wherever the exact key exists."""
    return [(g, history[g], s) for g, s in sorted(decided.items()) if g in history]


def loose(answer) -> str:
    """Diagnostic only (never a decision key): letters and digits of all strings, casefolded."""
    flat = json.dumps(answer, ensure_ascii=False) if not isinstance(answer, str) else answer
    return re.sub(r"[\W_]+", "", flat.casefold())


def typed_identity(result: dict):
    """DECISIONS.md 2026-11-08: shape plus NFC/whitespace-normalized elements; else not comparable."""
    if (
        result["status"] != "completed"
        or result["parse_status"] == "unparseable"
        or result["abstained"]
    ):
        return None

    def norm(v):
        if isinstance(v, str):
            return normalize_text(v)
        return [norm(x) for x in v] if isinstance(v, list) else v

    return json.dumps(norm(result["answer"]), ensure_ascii=False, sort_keys=True)


def boot(clusters: dict[str, list[float]], weighting: str, resamples=RESAMPLES, seed=SEED):
    """Whole-publication percentile interval of the item-weighted or publication-weighted mean."""
    papers = sorted(clusters)
    if len(papers) < 2:
        return None, None
    if weighting == "item":
        parts = [(sum(clusters[p]), len(clusters[p])) for p in papers]
    else:
        parts = [(sum(clusters[p]) / len(clusters[p]), 1) for p in papers]
    rng = random.Random(seed)
    draws = []
    for _ in range(resamples):
        sample = rng.choices(parts, k=len(parts))
        draws.append(sum(s for s, _ in sample) / sum(n for _, n in sample))
    draws.sort()
    return draws[int(0.025 * resamples)], draws[int(0.975 * resamples) - 1]


def estimate(rows: list[tuple], terms: tuple[int, ...], resamples=RESAMPLES) -> dict:
    """rows: (paper, v1, v2, ...) with 1, 0 or None; the estimand is the mean of sum(terms * v).

    Complete cases for the point estimate; bounds put every unknown at its extreme."""
    complete: dict[str, list[float]] = defaultdict(list)
    low = high = 0
    for paper, *values in rows:
        low += sum(t * (v if v is not None else int(t < 0)) for t, v in zip(terms, values))
        high += sum(t * (v if v is not None else int(t > 0)) for t, v in zip(terms, values))
        if None not in values:
            complete[paper].append(sum(t * v for t, v in zip(terms, values)))
    flat = [x for v in complete.values() for x in v]
    out = {
        "planned": len(rows),
        "complete": len(flat),
        "publications": len(complete),
        "estimate": sum(flat) / len(flat) if flat else None,
        "publication_weighted": (
            sum(sum(v) / len(v) for v in complete.values()) / len(complete) if complete else None
        ),
        "bound_low": low / len(rows) if rows else None,
        "bound_high": high / len(rows) if rows else None,
    }
    out["ci_low"], out["ci_high"] = boot(complete, "item", resamples) if flat else (None, None)
    out["pw_ci_low"], out["pw_ci_high"] = (
        boot(complete, "publication", resamples) if flat else (None, None)
    )
    return out


# ---- check: package, approvals, authorization, history ---------------------------------------


class Checks(list):
    def add(self, name: str, ok: bool, detail="") -> None:
        self.append({"check": name, "pass": bool(ok), "detail": detail})
        if not ok:
            raise SystemExit(f"check failed: {name} {detail}")


def extract(archive: Path, target: Path, checks: Checks) -> None:
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        safe = len(names) == len(set(names)) and all(
            not n.startswith("/")
            and "\\" not in n
            and ".." not in n.split("/")
            and (i.external_attr >> 16) & 0o170000 in (0, 0o100000, 0o040000)
            for n, i in zip(names, z.infolist(), strict=True)
        )
        checks.add(f"safe member names and CRC: {archive.name}", safe and z.testzip() is None)
        target.mkdir(parents=True)
        z.extractall(target)


def verify_manifests(root: Path, checks: Checks) -> int:
    total = 0
    for manifest in sorted([*root.rglob("SHA256SUMS"), *root.rglob("MANIFEST.sha256")]):
        for line in manifest.read_text().splitlines():
            if not line.strip():
                continue
            digest, name = line.split(maxsplit=1)
            path = manifest.parent / name.strip().lstrip("*")
            if sha256_file(path) != digest:
                checks.add(f"manifest {manifest.relative_to(root)}: {name}", False)
            total += 1
    return total


def approvals(package: Path, work: Path, checks: Checks):
    checks.add("approval archive hash", sha256_file(package) == PACKAGE_SHA)
    top = work / "package"
    extract(package, top, checks)
    nested = work / "nested"
    for z in sorted([*top.glob("batch_approvals/*.zip"), *top.glob("original_inputs/*.zip")]):
        extract(z, nested / z.stem, checks)
    entries = verify_manifests(top, checks) + verify_manifests(nested, checks)
    checks.add("every package and nested manifest entry matches", True, f"{entries} entries")

    final_path = top / "pass14_stage_c_all_251_final_approved.csv"
    checks.add("final consolidated CSV hash", sha256_file(final_path) == FINAL_SHA)

    auth_path = DEFERRED_DIR / "authorization/deferred_stage_c_authorization_v1.json"
    auth = json.loads(auth_path.read_bytes())
    ledger = LEDGER.read_text(encoding="utf-8")
    checks.add(
        "Stage C authorization record and DECISIONS.md entry",
        sha256_file(auth_path) == AUTH_SHA
        and AUTH_SHA in ledger
        and "Deferred-arm exploratory Stage C amendment V1 approved" in ledger
        and auth["decision"] == "approved"
        and sha256_file(Path(auth["amendment_file"])) == auth["amendment_sha256"],
    )
    checks.add(private()["stage_b_label"], auth["stage_b"].startswith(private()["stage_b_prefix"]))

    original = {
        f"batch_{n:02d}": DEFERRED_DIR / f"stage_c_review/batch_{n:02d}" for n in range(1, 6)
    }
    original["supplement_S1"] = DEFERRED_DIR / "pre_review/stage_c_supplement"
    approved_csv = {
        k: next(nested.glob(f"*approval_package/pass14_stage_c_{k}_approved.csv"))
        for k in original
        if k != "supplement_S1"
    }
    approved_csv["supplement_S1"] = next(nested.glob("*/pass14_stage_c_S1_approved.csv"))
    snapshot = {}
    for name in ["supplement_S1", *[f"batch_{n:02d}" for n in range(1, 6)]]:
        folder = original[name]
        checks.add(
            f"{name}: manifest equals the authorized batch",
            sha256_file(folder / "MANIFEST.sha256") == auth["review_batch_manifest_sha256"][name],
        )
        pattern = "stage_c_supplement_S1" if name == "supplement_S1" else f"stage_c_{name}"
        sent = list(nested.glob(f"*/{pattern}"))
        checks.add(
            f"{name}: reviewed files equal the authorized originals",
            len(sent) == 1
            and all(
                (sent[0] / f).read_bytes() == (folder / f).read_bytes()
                for f in ("MANIFEST.sha256", "cases.md", "decisions_template.csv", "RUBRIC.md")
            ),
        )
        template = reformulation_study.read_csv(folder / "decisions_template.csv")
        rows = reformulation_study.read_csv(approved_csv[name])
        checks.add(
            f"{name}: approved rows match the template identities in order",
            [(r["packet_id"], r["group"]) for r in rows]
            == [(r["packet_id"], r["group"]) for r in template],
        )
        proposal = [
            p
            for p in approved_csv[name].parent.glob("*proposed.csv")
            if p.name.startswith(approved_csv[name].name.removesuffix("_approved.csv"))
            and p.read_bytes() == approved_csv[name].read_bytes()
        ]
        record = list(approved_csv[name].parent.glob("*approval_record.md"))
        checks.add(
            f"{name}: approval record lists the approved bytes, which equal a retained proposal",
            bool(proposal)
            and any(sha256_file(approved_csv[name]) in r.read_text() for r in record),
        )
        snapshot.update({r["packet_id"]: r for r in rows})
    original_counts = Counter(r["status"] for r in snapshot.values())
    checks.add(
        "individual approvals: 251, 61 correct, 190 incorrect",
        len(snapshot) == 251 and original_counts == {"correct": 61, "incorrect": 190},
    )
    whole = reformulation_study.read_csv(top / "pass14_stage_c_all_251_approved_snapshot.csv")
    checks.add(
        "snapshot equals the six approved files", {r["packet_id"]: r for r in whole} == snapshot
    )
    final = {r["packet_id"]: r for r in reformulation_study.read_csv(final_path)}
    counts = Counter(r["status"] for r in final.values())
    checks.add(
        "final: 251 unique groups, 59 correct, 192 incorrect, none pending",
        len(final) == 251
        and len({r["group"] for r in final.values()}) == 251
        and counts == {"correct": 59, "incorrect": 192}
        and all(r["rationale"].strip() for r in final.values()),
    )
    changed = sorted(k for k in final if final[k] != snapshot[k])
    checks.add(
        "exactly the two amendments, correct to incorrect; 249 rows unchanged",
        changed == sorted(private()["amended"])
        and all(
            (snapshot[k]["status"], final[k]["status"], final[k]["group"])
            == ("correct", "incorrect", snapshot[k]["group"])
            for k in changed
        ),
    )
    record = (top / "pass14_stage_c_final_approval_record.md").read_text()
    checks.add("final approval record cites the final CSV", FINAL_SHA in record)
    named = {k for k, r in final.items() if "upplement" in r["rationale"] and k.startswith("R14C")}
    checks.add(
        "supplement-citing rationales are within the listed eight",
        named <= set(private()["supplement"]),
    )
    return final


def load_items():
    raw = [json.loads(x) for x in ITEMS.read_text(encoding="utf-8").splitlines()]
    checks = sha256_file(ITEMS) == reformulation_study.BENCHMARK_ITEMS_SHA256
    if not checks:
        raise SystemExit("items.jsonl is not the frozen release")
    return {r["item_id"]: r for r in raw}, {
        r["item_id"]: BenchmarkItem.model_validate(r) for r in raw
    }


def confirmatory_history(items):
    """All 80 confirmatory queue handles with their exact keys, including non_evaluable ones,
    which publish no reviewer score and are therefore invisible to the published reuse map."""
    queue = {e["handle"]: e for e in json.loads((HISTORY / "reviewer/queue.json").read_bytes())}
    decisions = json.loads((HISTORY / "reviewer/decisions.json").read_bytes())
    mapping = json.loads((HISTORY / "provenance/mapping.json").read_bytes())
    results = deferred_arms.load_results(BATCH)
    item_of = {r["observation_key"]: r["item_id"] for r in results.values()}
    out = {}
    for handle, e in queue.items():
        item_id = item_of[mapping[handle][0]]
        answers = [json.loads(a) for a in e["answers"]]
        groups = {
            reformulation_study.adjudication_group(
                items[item_id], e["automatic_reason"], e["interpreted"], a
            )
            for a in answers
        }
        if len(groups) != 1:
            raise SystemExit(f"{handle}: more than one decision key")
        out[handle] = {
            "handle": handle,
            "group": groups.pop(),
            "item_id": item_id,
            "answers": answers,
            "reason": e["automatic_reason"],
            "status": decisions[handle]["status"],
            "rationale": decisions[handle]["rationale"],
            "at_utc": decisions[handle]["at_utc"],
            "references": e["source_references"],
        }
    return out


def check(args) -> None:
    checks = Checks()
    final = approvals(args.package, args.work, checks)
    raw, items = load_items()

    # reproduce the deferred-arm batch extraction scoring and reuse path (includes the 1,830 confirmatory statuses)
    again = args.work / "revalidation"
    run = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("deferred_arms.py")),
            "prepare",
            "--batch",
            str(BATCH),
            "--contexts",
            str(CONTEXTS / "contexts.json"),
            "--items",
            str(ITEMS),
            "--published",
            str(PUBLISHED),
            "--published-context-root",
            str(CONTEXTS / "published"),
            "--out-dir",
            str(again),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    checks.add(
        "1,830 published confirmatory Stage C statuses reproduced",
        "confirmatory check: 1830/1830" in run.stdout,
    )
    checks.add(
        "deferred scoring rerun is byte-identical to the deferred correctness revalidation",
        (again / "observations.csv").read_bytes()
        == (DEFERRED_DIR / "revalidation/observations.csv").read_bytes(),
    )
    rows = reformulation_study.read_csv(again / "observations.csv")
    keys = {
        r["packet_id"]: r
        for r in reformulation_study.read_csv(
            DEFERRED_DIR / "stage_c_key_unmasked_DO_NOT_UPLOAD/stage_c_key_unmasked.csv"
        )
    }
    sup = reformulation_study.read_csv(
        DEFERRED_DIR / "pre_review/key_unmasked_DO_NOT_UPLOAD/supplement_key_unmasked.csv"
    )
    for r in sup:
        checks.add(f"{r['packet_id']}: S1 token", final[r["packet_id"]]["group"] == r["token"])
        keys[r["packet_id"]] = r
    checks.add("one key row per approved packet", set(keys) == set(final))
    for p, k in keys.items():
        if p.startswith("R14C") and final[p]["group"] != k["group"]:
            checks.add(f"{p}: group", False)
    decided = {keys[p]["group"]: final[p]["status"] for p in final}
    packet_of = {keys[p]["group"]: p for p in final}
    open_rows = [r for r in rows if r["stage_c_group"] and not r["stage_c_basis"]]
    mapped: dict[str, set] = defaultdict(set)
    for r in open_rows:
        mapped[r["stage_c_group"]].add(r["observation_key"])
    checks.add(
        "2,745 observations: 2,193 settled, 552 covered by exactly the 251 approved groups",
        (len(rows), len(rows) - len(open_rows), len(open_rows)) == (2745, 2193, 552)
        and set(mapped) == set(decided),
    )
    checks.add(
        "observation-to-group mapping equals the review keys",
        all(set(keys[p]["observation_keys"].split()) == mapped[keys[p]["group"]] for p in final),
    )
    adjudicated = reformulation_study.published_adjudications(PUBLISHED)
    checks.add(
        "reused published adjudications agree with the published records",
        all(
            adjudicated[r["stage_c_group"]]["status"] == r["stage_c_status"]
            for r in rows
            if r["stage_c_basis"] == "reused_adjudication"
        ),
    )

    # history by exact decision key
    history = confirmatory_history(items)
    by_group: dict[str, list] = defaultdict(list)
    for h in history.values():
        by_group[h["group"]].append((h["handle"], h["status"]))
    checks.add(
        "confirmatory keys rebuilt: all published reviewer groups found with the same status",
        all(
            g in by_group and {s for _, s in by_group[g]} == {v["status"]}
            for g, v in adjudicated.items()
        ),
        f"{len(history)} handles, {len(adjudicated)} published groups",
    )
    reform = {
        d["group"]: d
        for d in reformulation_study.read_csv(DATA / f"{L.REFORMULATION}/combined_decisions.csv")
        if d["stage"] == "C"
    }
    for g, d in reform.items():
        by_group[g].append((f"reformulation {d['packet_id']}", d["status"]))
    found = collisions(by_group, decided)
    table, conflicts = [], []
    for group, past, status in found:
        agree = {s for _, s in past} == {status}
        table.append(
            {
                "packet_id": packet_of[group],
                "group": group,
                "historical": "; ".join(f"{n}={s}" for n, s in past),
                "deferred": status,
                "result": "consistent" if agree else "CONFLICT",
                "supplement_dependent": packet_of[group] in private()["supplement"],
            }
        )
        if not agree:
            conflicts.append((packet_of[group], group, past, status))

    # same item, different key: named cases and loose-answer matches
    cases = {
        r["group"]: r for r in reformulation_study.read_csv(again / "stage_c_review_cases.csv")
    }
    answers = {r["stage_c_group"]: json.loads(r["answer"]) for r in open_rows}
    watched = {history[h]["item_id"] for h in private()["named"]}
    related, similar = [], []
    for p, f in sorted(final.items()):
        group = keys[p]["group"]
        item = keys[p]["item_id"]
        for h in history.values():
            if h["item_id"] != item:
                continue
            same_text = any(loose(a) == loose(answers[group]) for a in h["answers"])
            row = {
                "item_id": item,
                "historical": h["handle"],
                "historical_status": h["status"],
                "historical_answer": json.dumps(h["answers"], ensure_ascii=False),
                "packet_id": p,
                "deferred_status": f["status"],
                "deferred_answer": json.dumps(answers[group], ensure_ascii=False),
                "relation": "exact_key" if h["group"] == group else "different_key",
                "supplement_dependent": p in private()["supplement"],
            }
            if item in watched:
                related.append(row)
            if same_text and h["group"] != group:
                similar.append(row)
    loose_groups: dict[tuple, set] = defaultdict(set)
    for p, f in final.items():
        g = keys[p]["group"]
        loose_groups[keys[p]["item_id"], loose(answers[g])].add((p, f["status"]))
    internal = [sorted(v) for v in loose_groups.values() if len({s for _, s in v}) > 1]

    for name, data in (
        ("consistency/exact_key_matches.csv", table),
        ("consistency/named_item_history.csv", related),
        ("consistency/loose_answer_matches_different_key.csv", similar),
    ):
        reformulation_study.write_new(OUT / name, csv_text(data) if data else "none\n")
    packets = [
        "# Stage C historical decision conflicts",
        "",
        "Each case has one exact decision key (item, rules, automatic reason, scorer reading, normalized",
        "answer) with a recorded confirmatory decision and a different newly approved decision. No arm,",
        "representation or count is shown. Please decide these before opening any provisional result.",
        "",
        "- `carry_historical`: the deferred observations take the historical status (same key, same",
        "  decision, as in all other reuse). `non_evaluable` stays unresolved; it is not `incorrect`.",
        "- `apply_deferred_judgment`: the deferred observations take the newly approved status. The",
        "  confirmatory record is unchanged and the divergence is disclosed.",
        "",
        "Neither option edits a historical record or the approved decision file.",
        "",
    ]
    template, held = [], []
    for n, (p, group, past, status) in enumerate(conflicts, 1):
        handle = past[0][0]
        h = history[handle]
        item = raw[h["item_id"]]
        refs = list(dict.fromkeys(r["source_text"] for v in h["references"].values() for r in v))
        packets += [
            f"## K{n:02d}: {handle} and {p}",
            "",
            f"**Question:** {item['question']}",
            "",
            f"**Frozen reference:** {reference(item)}",
            "",
            f"**Response (same key):** `{json.dumps(answers[group], ensure_ascii=False)}`",
            "",
            f"**Historical response:** `{json.dumps(h['answers'], ensure_ascii=False)}`",
            "",
            "**Frozen reference extract(s):**",
            "",
            *[f"> {' '.join(t.split())}\n" for t in refs],
            f"**Historical decision** ({handle}, {h['at_utc']}): `{h['status']}`. {h['rationale']}",
            "",
            f"**Newly approved decision** ({p}): `{status}`. {final[p]['rationale']}",
            "",
            "**Evidence difference:** "
            + (
                "the new decision relies on supplementary source material that the historical decision "
                "did not have."
                if p in private()["supplement"]
                else "none recorded; both decisions cite only the frozen reference material."
            ),
            "",
        ]
        template.append(
            {"conflict_id": f"K{n:02d}", "packet_id": p, "resolution": "", "rationale": ""}
        )
        held.append(
            {
                "conflict_id": f"K{n:02d}",
                "packet_id": p,
                "group": group,
                "historical_handle": handle,
                "historical_status": h["status"],
                "deferred_status": status,
                "supplement_dependent": p in private()["supplement"],
            }
        )
        checks.add(
            f"K{n:02d} frozen question matches",
            p.startswith("R14S") or cases[group]["question"] == item["question"],
        )
    if conflicts:
        reformulation_study.write_new(OUT / "conflicts/CONFLICT_PACKETS.md", "\n".join(packets))
        reformulation_study.write_new(
            OUT / "conflicts/resolutions_template.csv", csv_text(template)
        )
    reformulation_study.write_new(
        OUT / "consistency/summary.json",
        reformulation_study.dump(
            {
                "exact_key_matches": len(table),
                "consistent": sum(t["result"] == "consistent" for t in table),
                "conflicts": held,
                "deferred_internal_loose_disagreements": internal,
                "loose_matches_different_key": len(similar),
                "confirmatory_handles": len(history),
                "reformulation_decisions": len(reform),
            }
        ),
    )
    reformulation_study.write_new(
        OUT / "validation/approval_and_history_checks.json",
        reformulation_study.dump({"all_pass": True, "checks": list(checks)}),
    )
    print(f"{len(checks)} checks passed; {len(table)} exact-key matches, {len(held)} conflicts")


# ---- integrate and analyse -------------------------------------------------------------------


def integrate_rows(rows, final, keys, held: dict, resolutions: dict):
    """Deferred rows with the final status and its basis. `held`: packet -> historical status."""
    by_group = {keys[p]["group"]: p for p in final}
    out = []
    for r in rows:
        p = by_group.get(r["stage_c_group"]) if not r["stage_c_basis"] else None
        status, basis = r["stage_c_status"], r["stage_c_basis"]
        if basis == "reused_adjudication":
            basis = "reused_published_adjudication"
        if p:
            status = final[p]["status"]
            basis = (
                "researcher_amendment"
                if p in private()["amended"]
                else "researcher_decision_supplementary_batch_S1"
                if p.startswith("R14S")
                else "researcher_decision_supplemental_source"
                if p in private()["supplement"]
                else "researcher_decision"
            )
            if p in held:
                choice = resolutions.get(p)
                if choice == "carry_historical":
                    status, basis = held[p], "conflict_resolved_historical_status"
                elif choice == "apply_deferred_judgment":
                    basis = "conflict_resolved_deferred_judgment"
                else:
                    status, basis = "held_conflict", "held_historical_conflict"
        elif status not in BINARY or not basis:
            raise SystemExit(f"{r['observation_key']}: unsettled without an approved decision")
        out.append(
            {
                **{
                    k: r[k]
                    for k in (
                        "arm",
                        "item_id",
                        "paper_id",
                        "answer_class",
                        "representation",
                        "repeat",
                        "observation_key",
                        "stage_c_group",
                    )
                },
                "packet_id": p or "",
                "correctness": status,
                "basis": basis,
                "supplement_dependent": bool(p and p in private()["supplement"]),
                "automatic_reason": r["stage_c_reason"] if not p else "",
            }
        )
    return out


def confirmatory_rows(results, items):
    scores = {}
    for path in (PUBLISHED / "evaluation/stage_c/stage_c_score").glob("*.json"):
        v = json.loads(path.read_bytes())
        if v["basis"] == "reviewer" or v["observation_key"] not in scores:
            scores[v["observation_key"]] = v["status"]
    return [
        {
            "arm": "confirmatory",
            "item_id": i,
            "paper_id": items[i].paper_id,
            "answer_class": items[i].answer_class,
            "representation": rep,
            "repeat": str(n),
            "observation_key": res["observation_key"],
            "correctness": scores[res["observation_key"]],
        }
        for (arm, i, rep, n), res in sorted(results.items())
        if arm == "confirmatory"
    ]


def analyse(deferred_rows, confirmatory, results, drop: set, unknown: set) -> dict:
    """All contrasts for one scenario. `drop`: items removed everywhere; `unknown`: observations
    whose label is set unresolved (never relabelled)."""
    table, paper, klass = {}, {}, {}
    for r in [*deferred_rows, *confirmatory]:
        if r["item_id"] in drop:
            continue
        v = None if r["observation_key"] in unknown else BINARY.get(r["correctness"])
        table[r["arm"], r["representation"], r["item_id"], int(r["repeat"])] = v
        paper[r["item_id"]] = r["paper_id"]
        klass[r["item_id"]] = r["answer_class"]
    ids = sorted(paper)
    closed = "closed_book"

    def col(arm, rep, item, repeat=1):
        return table[arm, rep, item, repeat]

    def est(arms, terms, sel=ids):
        return estimate([(paper[i], *[col(a, r, i) for a, r in arms]) for i in sel], terms)

    def states(arm, rep):
        c = Counter(col(arm, rep, i) for i in ids)
        return {"correct": c[1], "incorrect": c[0], "unresolved": c[None]}

    rates, contrasts, matched, change, transitions, pairs = [], [], [], [], [], []
    configs = (
        [("confirmatory", r) for r in REPS] + [(a, r) for a in OPEN for r in REPS] + [(closed, "")]
    )
    for arm, rep in configs:
        rates.append(
            {"arm": arm, "representation": rep, **states(arm, rep), **est([(arm, rep)], (1,))}
        )
    for arm in ("confirmatory", *OPEN):
        j, p = (arm, REPS[0]), (arm, REPS[1])
        contrasts.append({"arm": arm, **est([j, p], (1, -1))})
        c = Counter((col(*j, i), col(*p, i)) for i in ids)
        pairs.append(
            {
                "arm": arm,
                "both_correct": c[1, 1],
                "jats_only": c[1, 0],
                "pdf_only": c[0, 1],
                "neither": c[0, 0],
                "pair_unresolved": sum(n for k, n in c.items() if None in k),
            }
        )
    for arm in OPEN:
        change.append(
            {
                "arm": arm,
                **est(
                    [
                        (arm, REPS[0]),
                        (arm, REPS[1]),
                        ("confirmatory", REPS[0]),
                        ("confirmatory", REPS[1]),
                    ],
                    (1, -1, -1, 1),
                ),
            }
        )
    for arm in (*OPEN, closed):
        for rep in REPS:
            own = (arm, rep if arm != closed else "")
            base = ("confirmatory", rep)
            first, second = (own, base)
            matched.append(
                {
                    "comparison": f"{arm} minus confirmatory",
                    "representation": rep,
                    **est([first, second], (1, -1)),
                }
            )
            c = Counter((col(*base, i), col(*own, i)) for i in ids)
            name = {1: "correct", 0: "incorrect", None: "unresolved"}
            for a in (1, 0, None):
                for b in (1, 0, None):
                    transitions.append(
                        {
                            "arm": arm,
                            "representation": rep,
                            "confirmatory": name[a],
                            "arm_state": name[b],
                            "items": c[a, b],
                        }
                    )
    by_class = []
    for k in sorted(set(klass.values())):
        sel = [i for i in ids if klass[i] == k]
        by_class.append({"answer_class": k, **est([(closed, "")], (1,), sel)})
    # closed-book repeats: per item, never pooled as independent observations
    by_repeat = [
        {"repeat": n, **estimate([(paper[i], col(closed, "", i, n)) for i in ids], (1,))}
        for n in (1, 2, 3)
    ]
    c = Counter()
    for i in ids:
        res = [results[closed, i, "", n] for n in (1, 2, 3)]
        c["items"] += 1
        c["raw_output_identical"] += len({r["raw_output"] for r in res}) == 1
        identity = [typed_identity(r) for r in res]
        if None not in identity:
            c["typed_answer_comparable"] += 1
            c["typed_answer_identical"] += len(set(identity)) == 1
        state = [col(closed, "", i, n) for n in (1, 2, 3)]
        if None not in state:
            c["correctness_evaluable_all_three"] += 1
            c["correctness_discordant"] += len(set(state)) > 1
        c["repeat1_abstained"] += bool(res[0]["abstained"])
        c["repeat1_unparseable"] += res[0]["parse_status"] == "unparseable"
    return {
        "rates": rates,
        "representation_contrasts": contrasts,
        "representation_pair_counts": pairs,
        "change_in_representation_contrast": change,
        "matched_against_confirmatory": matched,
        "transitions": transitions,
        "closed_book_by_answer_class": by_class,
        "closed_book_by_repeat": by_repeat,
        "closed_book_consistency": dict(c),
    }


def load_results():
    """Batch results; closed book (one condition) is re-keyed to the empty representation."""
    results = deferred_arms.load_results(BATCH)
    conditions = {k[2] for k in results if k[0] == "closed_book"}
    if len(conditions) != 1:
        raise SystemExit(f"closed book has several conditions {conditions}")
    return {
        (k[0], k[1], "" if k[0] == "closed_book" else k[2], k[3]): v for k, v in results.items()
    }


def integrate(args) -> None:
    summary = json.loads((OUT / "consistency/summary.json").read_bytes())
    checks = Checks()
    final = {
        r["packet_id"]: r
        for r in reformulation_study.read_csv(
            args.work / "package/pass14_stage_c_all_251_final_approved.csv"
        )
    }
    checks.add(
        "final CSV hash",
        sha256_file(args.work / "package/pass14_stage_c_all_251_final_approved.csv") == FINAL_SHA,
    )
    keys = {
        r["packet_id"]: r
        for r in reformulation_study.read_csv(
            DEFERRED_DIR / "stage_c_key_unmasked_DO_NOT_UPLOAD/stage_c_key_unmasked.csv"
        )
    }
    keys.update(
        {
            r["packet_id"]: r
            for r in reformulation_study.read_csv(
                DEFERRED_DIR / "pre_review/key_unmasked_DO_NOT_UPLOAD/supplement_key_unmasked.csv"
            )
        }
    )
    held = {c["packet_id"]: c["historical_status"] for c in summary["conflicts"]}
    resolutions = {}
    if args.resolutions:
        for r in reformulation_study.read_csv(args.resolutions):
            if r["resolution"] not in RESOLUTIONS or not r["rationale"].strip():
                raise SystemExit(f"{r['packet_id']}: resolution and rationale required")
            resolutions[r["packet_id"]] = r["resolution"]
        checks.add("every conflict resolved, nothing else", set(resolutions) == set(held))
    out = OUT / ("final" if args.resolutions else "integration")
    stats = out if args.resolutions else OUT / "provisional_DO_NOT_OPEN_BEFORE_CONFLICT_DECISIONS"
    rows = reformulation_study.read_csv(DEFERRED_DIR / "revalidation/observations.csv")
    integrated = integrate_rows(rows, final, keys, held, resolutions)
    _, items = load_items()
    results = load_results()
    confirmatory = confirmatory_rows(results, items)
    checks.add(
        "2,745 deferred and 1,830 confirmatory rows",
        (len(integrated), len(confirmatory)) == (2745, 1830),
    )
    checks.add(
        "held observations are exactly the conflicting groups",
        {r["packet_id"] for r in integrated if r["correctness"] == "held_conflict"}
        == set(held) - set(resolutions),
    )
    decisions = [
        {
            **final[p],
            "decision_key": keys[p]["group"],
            "supplement_dependent": p in private()["supplement"],
            "amended": p in private()["amended"],
            "integration": "integrated"
            if p not in held
            else resolutions.get(p, "held_historical_conflict"),
        }
        for p in sorted(final)
    ]
    reformulation_study.write_new(out / "integrated_decisions.csv", csv_text(decisions))
    reformulation_study.write_new(out / "deferred_correctness.csv", csv_text(integrated))
    reformulation_study.write_new(
        out / "confirmatory_correctness_as_published.csv", csv_text(confirmatory)
    )
    reformulation_study.write_new(
        out / "basis_counts.json",
        reformulation_study.dump(dict(Counter(r["basis"] for r in integrated))),
    )

    supplement = {r["observation_key"] for r in integrated if r["supplement_dependent"]}
    held_rows = [r for r in integrated if r["packet_id"] in held]
    if args.resolutions:
        treatments = {"resolved": integrated}
    else:
        treatments = {
            "held_unresolved": integrated,
            "if_deferred_judgments_applied": integrate_rows(
                rows, final, keys, held, {p: RESOLUTIONS[1] for p in held}
            ),
        }
    reformulation_study.write_new(
        stats / "statistics/held_observations.csv",
        csv_text(
            [
                {
                    k: r[k]
                    for k in (
                        "packet_id",
                        "arm",
                        "representation",
                        "repeat",
                        "item_id",
                        "observation_key",
                    )
                }
                for r in held_rows
            ]
        )
        if held_rows
        else "none\n",
    )
    write_statistics(stats, treatments, confirmatory, results, supplement, checks)
    reformulation_study.write_new(
        out / "integration_checks.json",
        reformulation_study.dump({"all_pass": True, "checks": list(checks)}),
    )
    print(
        f"{len(checks)} checks passed; held observations: {sum(r['correctness'] == 'held_conflict' for r in integrated)}"
    )


def write_statistics(stats, treatments, confirmatory, results, supplement: set, checks: Checks):
    """Every treatment under every sensitivity; the first treatment must give the published
    confirmatory result."""
    everything = {}
    for treatment, data in treatments.items():
        for sensitivity, drop, unknown in (
            ("all_items", set(), set()),
            ("excluding_source_inconsistent_item", {SOURCE_ITEM}, set()),
            ("supplement_dependent_unresolved", set(), supplement),
        ):
            everything[f"{treatment}|{sensitivity}"] = analyse(
                data, confirmatory, results, drop, unknown
            )
    published = reformulation_study.read_csv(
        DATA / f"{L.MECHANISM}/closure/source_inconsistency/confirmatory_full_reproduced.csv"
    )
    excluded = reformulation_study.read_csv(
        DATA / f"{L.MECHANISM}/closure/source_inconsistency/confirmatory_item_excluded.csv"
    )
    first = next(iter(treatments))
    for sensitivity, table in (
        ("all_items", published),
        ("excluding_source_inconsistent_item", excluded),
    ):
        r = next(x for x in table if x["outcome"] == "answer_correct")
        mine = everything[f"{first}|{sensitivity}"]["representation_contrasts"][0]
        checks.add(
            f"confirmatory correctness contrast equals the R result ({sensitivity})",
            mine["complete"] == int(r["n_complete"])
            and abs(mine["estimate"] - float(r["rd"])) < 1e-12
            and abs(mine["publication_weighted"] - float(r["equal_paper_rd"])) < 1e-12
            and abs(mine["bound_low"] - float(r["bound_lower"])) < 1e-12
            and abs(mine["bound_high"] - float(r["bound_upper"])) < 1e-12,
        )
    reformulation_study.write_new(
        stats / "statistics/statistics.json", reformulation_study.dump(everything)
    )
    for name in next(iter(everything.values())):
        if name == "closed_book_consistency":
            data = [{"scenario": s, **v[name]} for s, v in everything.items()]
        else:
            data = [{"scenario": s, **row} for s, v in everything.items() for row in v[name]]
        reformulation_study.write_new(stats / f"statistics/{name}.csv", csv_text(data))


# ---- finalize: the approved conflict resolutions and the approved amendment -----------------


def effective_rows(integrated: list[dict], amendment: dict[str, tuple[str, str]]) -> list[dict]:
    """Apply `packet -> (expected previous status, new status)`; nothing else changes."""
    out, seen = [], set()
    for r in integrated:
        if r["packet_id"] in amendment:
            before, after = amendment[r["packet_id"]]
            if r["correctness"] != before:
                raise SystemExit(f"{r['packet_id']}: expected {before}, found {r['correctness']}")
            seen.add(r["packet_id"])
            r = {**r, "correctness": after, "basis": "researcher_consistency_amendment_C7"}
        out.append(r)
    if seen != set(amendment):
        raise SystemExit("amended packet without observations")
    return out


def finalize(args) -> None:
    checks = Checks()
    final = approvals(
        DEFERRED_DIR / "review/pass14_stage_c_final_approval_package.zip",
        args.work / "base",
        checks,
    )
    checks.add("conflict approval archive hash", sha256_file(args.package) == CONFLICT_SHA)
    pkg = args.work / "conflict"
    extract(args.package, pkg, checks)
    checks.add("conflict approval manifest: four entries match", verify_manifests(pkg, checks) == 4)
    res_path = pkg / "pass14_conflict_resolutions_approved.csv"
    (amend_path,) = sorted(pkg.glob("pass14_*_approved_amendment.csv"))
    expected = private()["amendment"]
    record = (pkg / "pass14_conflict_final_approval_record.md").read_text(encoding="utf-8")
    cited = [
        res_path,
        pkg / "pass14_conflict_consistency_amendment_proposed.md",
        args.work / "base/package/pass14_stage_c_all_251_final_approved.csv",
    ]
    checks.add(
        "approval record cites the resolutions, proposal and base CSV",
        all(sha256_file(p) in record for p in cited),
    )
    sent = re.search(r"Original conflict ZIP SHA-256: ([0-9a-f]+)", record).group(1)
    checks.add(
        "approval record cites the conflict ZIP that was sent",
        args.sent_zip.exists() and sha256_file(args.sent_zip) == sent,
    )
    with zipfile.ZipFile(args.sent_zip) as z:
        checks.add(
            "sent conflict files equal the retained originals",
            sorted(z.namelist()) == ["CONFLICT_PACKETS.md", "resolutions_template.csv"]
            and all(z.read(n) == (OUT / "conflicts" / n).read_bytes() for n in z.namelist()),
        )
    resolutions = reformulation_study.read_csv(res_path)
    template = reformulation_study.read_csv(OUT / "conflicts/resolutions_template.csv")
    checks.add(
        private()["resolutions_label"],
        [(r["conflict_id"], r["packet_id"]) for r in resolutions]
        == [(r["conflict_id"], r["packet_id"]) for r in template]
        and all(
            r["resolution"] == private()["resolution"] and r["rationale"].strip()
            for r in resolutions
        ),
    )
    amendment = reformulation_study.read_csv(amend_path)
    a = amendment[0]
    checks.add(
        expected["label"],
        len(amendment) == 1
        and (a["packet_id"], a["previous_status"], a["approved_status"])
        == (expected["packet"], expected["previous"], expected["approved"])
        and (final[expected["packet"]]["group"], final[expected["packet"]]["status"])
        == (a["group"], expected["previous"])
        and a["rationale"].startswith(expected["rationale_prefix"]),
    )

    summary = json.loads((OUT / "consistency/summary.json").read_bytes())
    held = {c["packet_id"]: c["historical_status"] for c in summary["conflicts"]}
    choice = {r["packet_id"]: r["resolution"] for r in resolutions}
    checks.add("every conflict resolved, nothing else", set(choice) == set(held))
    keys = {
        r["packet_id"]: r
        for r in reformulation_study.read_csv(
            DEFERRED_DIR / "stage_c_key_unmasked_DO_NOT_UPLOAD/stage_c_key_unmasked.csv"
        )
    }
    keys.update(
        {
            r["packet_id"]: r
            for r in reformulation_study.read_csv(
                DEFERRED_DIR / "pre_review/key_unmasked_DO_NOT_UPLOAD/supplement_key_unmasked.csv"
            )
        }
    )
    _, items = load_items()
    history = confirmatory_history(items)
    reform = {
        d["group"]
        for d in reformulation_study.read_csv(DATA / f"{L.REFORMULATION}/combined_decisions.csv")
        if d["stage"] == "C"
    }
    checks.add(
        expected["key_label"],
        keys[expected["packet"]]["group"] not in reform | {h["group"] for h in history.values()},
    )

    rows = reformulation_study.read_csv(DEFERRED_DIR / "revalidation/observations.csv")
    change = {expected["packet"]: (expected["previous"], expected["approved"])}
    primary = effective_rows(integrate_rows(rows, final, keys, held, choice), change)
    previous = integrate_rows(rows, final, keys, held, {p: RESOLUTIONS[1] for p in held})
    results = load_results()
    confirmatory = confirmatory_rows(results, items)
    checks.add(
        "2,745 deferred and 1,830 confirmatory rows",
        (len(primary), len(confirmatory)) == (2745, 1830),
    )

    decisions = []
    for p in sorted(final):
        status = (
            held[p]
            if p in held and choice[p] == "carry_historical"
            else change[p][1]
            if p in change
            else final[p]["status"]
        )
        decisions.append(
            {
                "packet_id": p,
                "decision_key": keys[p]["group"],
                "approved_stage_c_status": final[p]["status"],
                "effective_status": status,
                "effective_basis": f"conflict_{choice[p]}"
                if p in held
                else "consistency_amendment_C7"
                if p in change
                else "approved_stage_c",
                "approved_stage_c_rationale": final[p]["rationale"],
                "resolution_or_amendment_rationale": next(
                    (r["rationale"] for r in [*resolutions, *amendment] if r["packet_id"] == p), ""
                ),
                "supplement_dependent": p in private()["supplement"],
                "amended_before_consolidation": p in private()["amended"],
                "observations": len(keys[p]["observation_keys"].split()),
            }
        )
    counts = Counter(d["effective_status"] for d in decisions)
    checks.add(
        "effective groups: 56 correct, 190 incorrect, 5 non_evaluable",
        counts == {"correct": 56, "incorrect": 190, "non_evaluable": 5},
        dict(counts),
    )
    mapping = {r["observation_key"]: r for r in primary}
    effective = {d["packet_id"]: d["effective_status"] for d in decisions}
    checks.add(
        "every mapped observation carries its group's effective status",
        all(
            mapping[o]["correctness"] == effective[p] and mapping[o]["packet_id"] == p
            for p in effective
            for o in keys[p]["observation_keys"].split()
        )
        and sum(d["observations"] for d in decisions) == 552,
    )
    changed = {
        r["observation_key"]
        for r, q in zip(primary, previous, strict=True)
        if r["correctness"] != q["correctness"]
    }
    affected = set(held) | set(change)
    checks.add(
        "primary and alternative differ exactly on the observations of the five packets",
        changed == {o for p in affected for o in keys[p]["observation_keys"].split()},
        f"{len(changed)} observations",
    )
    settled = {r["observation_key"]: r["stage_c_status"] for r in rows if r["stage_c_basis"]}
    checks.add(
        "2,193 settled observations unchanged",
        len(settled) == 2193 and all(mapping[o]["correctness"] == s for o, s in settled.items()),
    )

    out = OUT / "final"
    reformulation_study.write_new(out / "integrated_decisions.csv", csv_text(decisions))
    reformulation_study.write_new(out / "deferred_correctness.csv", csv_text(primary))
    reformulation_study.write_new(
        out / "confirmatory_correctness_as_published.csv", csv_text(confirmatory)
    )
    reformulation_study.write_new(
        out / "basis_counts.json",
        reformulation_study.dump(dict(Counter(r["basis"] for r in primary))),
    )
    reformulation_study.write_new(
        out / "affected_observations.csv",
        csv_text(
            [
                {
                    **{
                        k: r[k]
                        for k in (
                            "packet_id",
                            "arm",
                            "representation",
                            "repeat",
                            "item_id",
                            "observation_key",
                        )
                    },
                    "primary": mapping[r["observation_key"]]["correctness"],
                    "alternative": r["correctness"],
                }
                for r in previous
                if r["observation_key"] in changed
            ]
        ),
    )
    supplement = {r["observation_key"] for r in primary if r["supplement_dependent"]}
    write_statistics(
        out,
        {"resolved": primary, "previous_labels": previous},
        confirmatory,
        results,
        supplement,
        checks,
    )
    reformulation_study.write_new(
        out / "integration_checks.json",
        reformulation_study.dump({"all_pass": True, "checks": list(checks)}),
    )
    print(f"{len(checks)} checks passed; {len(changed)} observations differ between treatments")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("check")
    p.set_defaults(function=check)
    p.add_argument(
        "--package",
        type=Path,
        default=DEFERRED_DIR / "review/pass14_stage_c_final_approval_package.zip",
    )
    p.add_argument("--work", type=Path, required=True)
    p = sub.add_parser("integrate")
    p.set_defaults(function=integrate)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--resolutions", type=Path)
    p = sub.add_parser("finalize")
    p.set_defaults(function=finalize)
    p.add_argument(
        "--package",
        type=Path,
        default=DEFERRED_DIR / "review/pass14_conflict_final_approval_package.zip",
    )
    p.add_argument("--sent-zip", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
