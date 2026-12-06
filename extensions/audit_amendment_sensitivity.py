"""Scorer-audit amendment and item-exclusion sensitivity: recovered review inputs, the two approved audit amendments, item-exclusion sensitivity.

  provenance   verify the recovered review-input archive against the original review records
  amend        apply exactly the approved amendments to a new decision file; recompute secondary scoring
  sensitivity  post hoc exclusion of the benchmark item with a source-internal inconsistency
               (reformulation extension; the confirmatory outcomes are run by item_exclusion_sensitivity.R)

Writes only under <mechanism>/closure/. Approved files, primary scoring and frozen references are read only.
The exclusion analysis is a sensitivity analysis, never a replacement result or a benchmark repair.
"""

import argparse
import csv
import hashlib
import io
import json
import random
import re
import sys
import zipfile
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import locations as L
import reformulation_bounds
import reformulation_integration
import reformulation_study
import scorer_audit_sensitivity as pa
from evidence_loss_analysis import csv_text, jtext, read, record_hashes, sha_file, write

from biorag_repro.evaluation.stage_a import item_digest

REPS = ("JATS", "PDF_DOCLING")
ITEM = "q_fc2db90385b5416c827a24bb9313f8d2"
# The approved amendment (packet identities, approved file hash and the replacement notes) is a
# private research record. `amend` reads it from the JSON file given by --amendment; load_amendment
# sets these values.
TARGET = NOTES = APPROVED_SHA = NOTE_TARGET = NOTE_NOTES = None
TWINS = ()
BATCH_ZIPS = (
    "mechanism_batch_01_indexes.zip",
    *(f"mechanism_batch_0{n}_review.zip" for n in range(2, 7)),
    "mechanism_batch_04_supplement.zip",
)
BATCH1_FILES = (
    "README(4).md",
    "RUBRIC(1).md",
    "MASKING_DISCLOSURE.md",
    "cases.md",
    "chunks.md",
    "decision_template.csv",
)


def load_amendment(path) -> None:
    """Read the approved amendment: target and notes-only packet ids, equivalent packets, the
    sha256 of the approved decision file and the two replacement notes."""
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    g = globals()
    for key in ("TARGET", "NOTES", "APPROVED_SHA", "NOTE_TARGET", "NOTE_NOTES"):
        g[key] = spec[key]
    g["TWINS"] = tuple(spec["TWINS"])


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# ------------------------------------------------------------------ 1. provenance --


def safe_members(z: zipfile.ZipFile) -> bool:
    names = z.namelist()
    return len(names) == len(set(names)) and all(
        not n.startswith("/")
        and "\\" not in n
        and ".." not in n.split("/")
        and (i.external_attr >> 16) & 0o170000 in (0, 0o100000)
        for n, i in zip(names, z.infolist(), strict=True)
    )


def provenance(a) -> None:
    P = a.data / f"{L.MECHANISM}"
    archive, appr = P / "review/mechanism_original_review_inputs.zip", P / "review/approved_package"
    pkg = a.data / f"{L.DIAGNOSTICS}/mechanism/reviewer_supplemented"
    out = P / "closure/provenance"
    checks, detail = {}, {}
    with zipfile.ZipFile(archive) as z:
        checks["archive CRCs"] = z.testzip() is None
        checks["flat, unique, regular-file member names"] = safe_members(z) and all(
            "/" not in n for n in z.namelist()
        )
        if not all(checks.values()):
            sys.exit(jtext(checks))
        files = {n: z.read(n) for n in z.namelist()}
    manifest = dict(
        line.split("  ", 1)[::-1]
        for line in files["SHA256SUMS"].decode().splitlines()
        if line.strip()
    )
    checks["archive holds exactly the six batch 1 inputs, seven review zips and a manifest"] = set(
        files
    ) == {*BATCH1_FILES, *BATCH_ZIPS, "SHA256SUMS"}
    checks["internal manifest covers all 13 inputs and matches"] = set(manifest) == set(files) - {
        "SHA256SUMS"
    } and all(sha_bytes(files[n]) == h for n, h in manifest.items())

    records = {
        p.name: p.read_text(encoding="utf-8")
        for p in sorted(appr.glob("*.md"))
        if "record" in p.name or "amendment" in p.name
    }
    listed = defaultdict(list)  # name -> [(record, hash)]
    for rec, text in records.items():
        for name, h in record_hashes(text):
            listed[name].append((rec, h))
    comparisons = []
    for n in (*BATCH_ZIPS, *BATCH1_FILES):
        for rec, h in listed.get(n, []):
            comparisons.append(
                {
                    "input": n,
                    "inside_zip": "",
                    "record": rec,
                    "recorded_sha256": h,
                    "recovered_sha256": sha_bytes(files[n]),
                    "match": sha_bytes(files[n]) == h,
                }
            )
    checks["every one of the 13 recovered inputs is named with a hash in an original record"] = all(
        listed.get(n) for n in (*BATCH_ZIPS, *BATCH1_FILES)
    )

    members, unsafe = {}, []
    for zname in BATCH_ZIPS:
        with zipfile.ZipFile(io.BytesIO(files[zname])) as z:
            if z.testzip() is not None or not safe_members(z):
                unsafe.append(zname)
                continue
            for n in z.namelist():
                members[zname, n] = z.read(n)
    checks["nested zips: CRCs and safe member names"] = not unsafe
    recorded_members, unmatched = set(), []
    for rec, text in records.items():
        for name, h in record_hashes(text):
            holders = [k for k in members if k[1] == name]
            if not holders:
                continue
            hit = [k for k in holders if sha_bytes(members[k]) == h]
            comparisons.append(
                {
                    "input": name,
                    "inside_zip": ";".join(sorted(k[0] for k in hit)),
                    "record": rec,
                    "recorded_sha256": h,
                    "recovered_sha256": h if hit else sha_bytes(members[holders[0]]),
                    "match": bool(hit),
                }
            )
            recorded_members.update(hit)
            if not hit:
                unmatched.append((rec, name))
    checks["every recorded hash (inputs and zip members) matches the recovered bytes"] = all(
        c["match"] for c in comparisons
    )

    def retained(zname, n):
        direct = pkg / n if "/" in n else pkg / "documents" / n
        return direct if direct.is_file() else None

    differing, absent = [], []
    for (zname, n), b in members.items():
        p = retained(zname, n)
        if p is None:
            absent.append(f"{zname}:{n}")
        elif p.read_bytes() != b:
            differing.append(f"{zname}:{n}")
    checks["every zip member equals the retained supplemented reviewer package file"] = (
        not differing and not absent
    )
    batch1 = {
        n: (
            pkg / "batch_01" / n
            if (pkg / "batch_01" / n).is_file()
            else pkg / {"README(4).md": "README.md", "RUBRIC(1).md": "RUBRIC.md"}.get(n, n)
        )
        for n in BATCH1_FILES
    }
    checks["batch 1 inputs equal the retained reviewer package files"] = all(
        p.is_file() and p.read_bytes() == files[n] for n, p in batch1.items()
    )
    detail = {
        "archive_sha256": sha_file(archive),
        "records_read": {k: sha_bytes(v.encode()) for k, v in records.items()},
        "hash_comparisons": len(comparisons),
        "zip_members": len(members),
        "zip_members_named_with_a_hash_in_a_record": len(recorded_members),
        "unmatched": unmatched,
        "members_differing_from_retained_package": differing,
        "members_without_a_retained_counterpart": absent,
        "batch1_counterparts": {n: str(p.relative_to(a.data)) for n, p in batch1.items()},
    }
    if not all(checks.values()):
        sys.exit(jtext({"checks": checks, "detail": detail}))
    (out / "original_inputs").mkdir(parents=True, exist_ok=True)
    for n, b in files.items():
        t = out / "original_inputs" / n
        if t.exists() and t.read_bytes() != b:
            sys.exit(f"refusing to overwrite differing output: {t}")
        t.write_bytes(b)
    write(out / "input_hash_comparison.csv", csv_text(comparisons))
    write(
        out / "provenance_validation.json",
        jtext({"checks": checks, "detail": detail, "all_pass": True}),
    )
    print(
        jtext({"checks": checks, "hash_comparisons": len(comparisons), "zip_members": len(members)})
    )


# ------------------------------------------------------------------ 2. audit amendments --


def amended_decisions(approved: list[dict]) -> list[dict]:
    """Exactly two approved edits; every other cell and the row order are unchanged."""
    by = {r["packet_id"]: r for r in approved}
    if (
        by[TARGET]["researcher_classification"] != "scientific_error"
        or by[NOTES]["researcher_classification"] != "ambiguous_or_cannot_decide"
    ):
        raise ValueError(
            "approved starting classifications differ from those the amendment was approved against"
        )
    out = []
    for r in approved:
        r = dict(r)
        if r["packet_id"] == TARGET:
            r["researcher_classification"], r["notes"] = "format_or_scorer_limitation", NOTE_TARGET
        elif r["packet_id"] == NOTES:
            r["notes"] = NOTE_NOTES
        out.append(r)
    return out


def reclassify(integ: list[dict], decisions: list[dict]) -> list[dict]:
    cls = {r["packet_id"]: r["researcher_classification"] for r in decisions}
    return [
        {**r, "audit_classification": cls.get(r["packet_id"], r["audit_classification"])}
        if r["audit_set"] == "incorrect"
        else r
        for r in integ
    ]


def secondary(rows: list[dict], integ: list[dict], contexts: dict, label: str) -> dict:
    """The diagnostics secondary scenarios, computed with the diagnostics functions."""
    cons, opt = pa.derive(rows, integ, "incorrect"), pa.derive(rows, integ, "correct")
    low, high = (
        pa.contrast(pa.extreme_rows(rows, integ, "low")),
        pa.contrast(pa.extreme_rows(rows, integ, "high")),
    )
    bounds = pa.bound_assignments(rows, integ)
    if (
        abs(bounds["lower_exact"] - low["mean_jats_minus_pdf"]) > 1e-12
        or abs(bounds["upper_exact"] - high["mean_jats_minus_pdf"]) > 1e-12
    ):
        sys.exit("ambiguous-extreme bounds: pipeline and independent enumeration disagree")
    full = {
        "primary_frozen": reformulation_integration.analysis(
            rows, contexts, f"{label}: frozen primary scoring", None
        ),
        "secondary_conservative": reformulation_integration.analysis(
            cons, contexts, f"{label}: secondary, ambiguous retained incorrect", None
        ),
        "secondary_optimistic": reformulation_integration.analysis(
            opt, contexts, f"{label}: secondary, ambiguous credited", None
        ),
    }
    sets = {"primary_frozen": rows, "secondary_conservative": cons, "secondary_optimistic": opt}
    return {
        "full": full,
        "rows": sets,
        "scenarios": {k: pa.key_numbers(v, sets[k]) for k, v in full.items()},
        "ambiguous_extreme_assignment_scenarios": {
            "jats_ambiguous_incorrect_pdf_ambiguous_correct_(lower)": low,
            "jats_ambiguous_correct_pdf_ambiguous_incorrect_(upper)": high,
        },
        "ambiguous_extreme_bounds_independent_exact": bounds,
        "changes": pa.change_tables(rows, integ),
    }


def independent_correct(rows: list[dict], resamples=10_000) -> dict:
    """Question-weighted correctness and paired contrast without reformulation_study.summarize or <reformulation>."""
    by = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        if r["variant"] == "rewrite":
            by[r["item_id"]][r["ext_id"]][r["condition"]] = r["stage_c_status"]
    diffs, rates, pairs = [], {c: [] for c in REPS}, 0
    for q in sorted(by):
        done = [
            w for w in by[q].values() if all(w.get(c) in ("correct", "incorrect") for c in REPS)
        ]
        pairs += len(done)
        if done:
            for c in REPS:
                rates[c].append(Fraction(sum(w[c] == "correct" for w in done), len(done)))
            diffs.append(rates["JATS"][-1] - rates["PDF_DOCLING"][-1])

    def ci(values):
        rng, f = random.Random(reformulation_study.SEED), [float(v) for v in values]
        d = sorted(sum(rng.choices(f, k=len(f))) / len(f) for _ in range(resamples))
        return [d[int(0.025 * resamples)], d[int(0.975 * resamples) - 1]]

    return {
        "questions": len(diffs),
        "pairs": pairs,
        "difference": float(sum(diffs) / len(diffs)),
        "difference_ci": ci(diffs),
        "rates": {c: float(sum(v) / len(v)) for c, v in rates.items()},
        "rate_ci": {c: ci(v) for c, v in rates.items()},
    }


def agrees(ind: dict, kn: dict) -> bool:
    c = kn["paired_correct_contrast"]
    close = lambda x, y: all(abs(i - j) < 1e-12 for i, j in zip(x, y, strict=True))
    return (
        ind["pairs"] == c["paired_evaluable_rewrites"]
        and ind["questions"] == c["contributing_base_questions"]
        and close(
            [ind["difference"], *ind["difference_ci"]],
            [c["mean_jats_minus_pdf"], *c["bootstrap_95"]],
        )
        and all(
            close(
                [ind["rates"][r], *ind["rate_ci"][r]],
                [
                    kn["question_weighted_correct"][r]["mean_of_question_rates"],
                    *kn["question_weighted_correct"][r]["bootstrap_95"],
                ],
            )
            for r in REPS
        )
    )


def flatten(v, prefix=""):
    if isinstance(v, dict):
        for k, x in v.items():
            yield from flatten(x, f"{prefix}.{k}" if prefix else k)
    else:
        yield prefix, v


def load(a):
    csv.field_size_limit(10**8)
    rows = read(a.data / f"{L.REFORMULATION}/final_observations.csv")
    contexts = json.loads((a.data / "production/contexts_production.json").read_bytes())
    integ = read(a.data / f"{L.DIAGNOSTICS}/audit/audit_integrated_observations.csv")
    return rows, contexts, integ


def amend(a) -> None:
    load_amendment(a.amendment)
    C, audit, diag = (
        a.data / f"{L.MECHANISM}/closure/audit",
        a.data / f"{L.SENSITIVITY}/audit",
        a.data / f"{L.DIAGNOSTICS}/audit",
    )
    rows, contexts, integ_v1 = load(a)
    source = audit / "audit_decision_incorrect_all_approved.csv"
    checks = {"input decision file is the approved version": sha_file(source) == APPROVED_SHA}
    approved = read(source)
    v2 = amended_decisions(approved)
    changed_cells = [
        (x["packet_id"], k) for x, y in zip(approved, v2, strict=True) for k in x if x[k] != y[k]
    ]
    checks["exactly three cells change: one classification and two notes"] = sorted(
        changed_cells
    ) == sorted([(TARGET, "researcher_classification"), (TARGET, "notes"), (NOTES, "notes")])

    # the same-content packets and the packets sharing the faulty rationale
    members = defaultdict(list)
    for m in read(audit / "audit_members_incorrect.csv"):
        members[m["packet_id"]].append(m)
    cls = {r["packet_id"]: r["researcher_classification"] for r in v2}
    old = {r["packet_id"]: r for r in approved}
    listing = lambda p: " ".join(
        " ".join((json.loads(m["generated_answer"]) or [])[1:]) for m in members[p]
    )
    consistency = [
        {
            "packet_id": p,
            "role": role,
            "classification_before": old[p]["researcher_classification"],
            "classification_after": cls[p],
            "observations": len(members[p]),
            "elaboration_mentions_Recall": "Recall" in listing(p),
            "answer": " | ".join(sorted({m["generated_answer"] for m in members[p]})),
        }
        for p, role in [
            (TARGET, "amended"),
            *[(p, "equivalent_content") for p in TWINS],
            (NOTES, "notes_only"),
            *[
                (p, "shared_the_rationale_text")
                for p in sorted(old)
                if p != TARGET and old[p]["notes"] == old[TARGET]["notes"]
            ],
        ]
    ]
    checks["equivalent-content packets omit Recall and are format_or_scorer_limitation"] = all(
        r["classification_after"] == "format_or_scorer_limitation"
        and not r["elaboration_mentions_Recall"]
        for r in consistency
        if r["role"] == "equivalent_content"
    )
    checks["packets keeping the shared rationale do mention Recall"] = all(
        r["elaboration_mentions_Recall"]
        for r in consistency
        if r["role"] == "shared_the_rationale_text"
    )

    before = secondary(rows, integ_v1, contexts, "diagnostics (before amendment)")
    published = json.loads((diag / "secondary_scenarios.json").read_bytes())
    checks["pre-amendment recomputation equals published diagnostics results"] = all(
        json.loads(reformulation_study.dump(before[k])) == published[k]
        for k in (
            "scenarios",
            "ambiguous_extreme_assignment_scenarios",
            "ambiguous_extreme_bounds_independent_exact",
            "changes",
        )
    )

    integ = reclassify(integ_v1, v2)
    moved = [(x, y) for x, y in zip(integ_v1, integ, strict=True) if x != y]
    checks["exactly one integrated observation is reclassified"] = (
        len(moved) == 1 and moved[0][1]["packet_id"] == TARGET
    )
    after = secondary(rows, integ, contexts, "mechanism closure (amended audit)")
    counts = Counter(r["audit_classification"] for r in integ if r["audit_set"] == "incorrect")
    checks["amended observation counts 98/80/180/17"] = [
        counts[k] for k in pa.INCORRECT_CLASSES
    ] == [98, 80, 180, 17]
    unrelated = pa.verify_unrelated(rows, after["rows"]["secondary_conservative"], integ)
    checks["conservative: 98 changes, all credited, incorrect to correct, nothing else"] = (
        unrelated["changed_observations"] == 98
        and unrelated["all_changed_are_credited_fsl"]
        and unrelated["all_changes_incorrect_to_correct"]
        and unrelated["changes_in_any_other_column"] == 0
        and unrelated["previously_correct_retained"]
    )
    delta = {}
    for s in ("secondary_conservative", "secondary_optimistic"):
        d = [(x, y) for x, y in zip(before["rows"][s], after["rows"][s], strict=True) if x != y]
        delta[s] = [
            {
                "ext_id": y["ext_id"],
                "condition": y["condition"],
                "variant": y["variant"],
                "item_id": y["item_id"],
                "before": x["stage_c_status"],
                "after": y["stage_c_status"],
            }
            for x, y in d
        ]
        checks[f"{s}: exactly the amended observation differs from diagnostics"] = (
            len(d) == 1
            and d[0][1]["ext_id"] == moved[0][1]["ext_id"]
            and d[0][1]["condition"] == moved[0][1]["condition"]
        )
    checks["primary frozen rows and results unchanged"] = (
        before["scenarios"]["primary_frozen"] == after["scenarios"]["primary_frozen"]
        and after["rows"]["primary_frozen"] == rows
    )
    for s, r in after["rows"].items():
        checks[f"{s}: independent exact recomputation equals pipeline"] = agrees(
            independent_correct(r), after["scenarios"][s]
        )
    originals = {
        s: {
            c: [
                sum(
                    r["stage_c_status"] == "correct"
                    for r in v[s]
                    if r["variant"] == "original" and r["condition"] == c
                )
                for v in (before["rows"], after["rows"])
            ]
            for c in REPS
        }
        for s in after["rows"]
    }
    checks["original controls unaffected by the amendment"] = all(
        x == y for s in originals.values() for x, y in s.values()
    )

    changes = []
    old_k, new_k = dict(flatten(before["scenarios"])), dict(flatten(after["scenarios"]))
    for k in ("ambiguous_extreme_bounds_independent_exact",):
        old_k.update(flatten(before[k], k))
        new_k.update(flatten(after[k], k))
    for k in sorted(set(old_k) | set(new_k)):
        if old_k.get(k) != new_k.get(k):
            changes.append(
                {
                    "quantity": k,
                    f"{L.DIAGNOSTICS}": json.dumps(old_k.get(k)),
                    "amended": json.dumps(new_k.get(k)),
                }
            )
    rates = []
    for s, v in after["rows"].items():
        for variant in ("rewrite", "original"):
            for c in REPS:
                for stage, src in ((f"{L.DIAGNOSTICS}", before["rows"][s]), ("amended", v)):
                    sel = [r for r in src if r["variant"] == variant and r["condition"] == c]
                    k = sum(r["stage_c_status"] == "correct" for r in sel)
                    n = k + sum(r["stage_c_status"] == "incorrect" for r in sel)
                    rates.append(
                        {
                            "scoring": s,
                            "variant": variant,
                            "representation": c,
                            "version": stage,
                            "correct": k,
                            "evaluable": n,
                            "rate": k / n,
                        }
                    )

    if not all(checks.values()):
        sys.exit(jtext(checks))
    write(C / "audit_decision_incorrect_all_approved_v2.csv", csv_text(v2))
    write(C / "amendment_consistency_packets.csv", csv_text(consistency))
    write(C / "audit_integrated_observations.csv", csv_text(integ))
    for s in ("secondary_conservative", "secondary_optimistic"):
        write(
            C / f"{s.replace('secondary_', 'secondary_observations_')}.csv",
            reformulation_integration.to_csv(after["rows"][s]),
        )
        write(
            C / f"{s.replace('secondary_', 'secondary_full_analysis_')}.json",
            reformulation_study.dump(after["full"][s]),
        )
    write(
        C / "secondary_scenarios.json",
        reformulation_study.dump(
            {
                "label": "SECONDARY exploratory sensitivity, amended audit (mechanism closure); frozen primary scoring unchanged",
                **{
                    k: after[k]
                    for k in (
                        "scenarios",
                        "ambiguous_extreme_assignment_scenarios",
                        "ambiguous_extreme_bounds_independent_exact",
                        "changes",
                    )
                },
                "unrelated_change_verification": unrelated,
            }
        ),
    )
    write(C / "amendment_changes_vs_diagnostics.csv", csv_text(changes))
    write(C / "correct_counts_by_variant.csv", csv_text(rates))
    write(
        C / "validation.json",
        jtext(
            {
                "checks": checks,
                "all_pass": True,
                "observation_level_differences": delta,
                "counts": dict(counts),
                "input_sha256": {
                    "approved_v1": APPROVED_SHA,
                    "diagnostics_integrated": sha_file(diag / "audit_integrated_observations.csv"),
                    "reformulation_integration_rows": sha_file(
                        a.data / f"{L.REFORMULATION}/final_observations.csv"
                    ),
                },
            }
        ),
    )
    print(jtext({"checks": checks, "changed_quantities": len(changes)}))


# ------------------------------------------------------------------ 3. item exclusion --


def definition() -> dict:
    """The item-exclusion definition; its identity and item-specific text are private expectations."""
    x = L.expectations("item_exclusion")
    return {
        "id": x["id"],
        "excluded_item_id": ITEM,
        "paper_id": x["paper_id"],
        "rule": "Remove every observation of this benchmark item from every arm, representation, repeat and wording (original control and all reformulations together). Keep the publication's other items. Recompute with the established estimator and publication clustering.",
        "status": "post hoc targeted sensitivity analysis; not a confirmatory replacement, not a benchmark repair",
        "motivation": x["motivation"],
        "apply_to": [
            "confirmatory co-primary (done)",
            "reformulation extension (done)",
            "amended secondary scoring (done)",
            "deferred arms (when analysed)",
            "intervention evaluations (when run)",
        ],
    }


def source_table(a) -> dict:
    tables = {}
    for f in sorted(
        (a.data / f"{L.DIAGNOSTICS}/mechanism/reviewer_supplemented/documents").glob(
            "*.canonical.md"
        )
    ):
        text = f.read_text(encoding="utf-8")
        start = text.find("# Table structure")
        i = (
            text.find(L.expectations("item_exclusion")["table_caption"], start)
            if start >= 0
            else -1
        )
        if i >= 0:
            cells = {
                (int(r), int(c)): v.strip()
                for r, c, v in re.findall(
                    r"(?ms)^r(\d) c(\d) span [^|]*\|(.*?)(?=^r\d c\d span|^```)", text[i:]
                )[:45]
            }
            tables[f.name] = {
                cells[0, c]: dict(
                    zip(L.expectations("item_exclusion")["row_labels"], (cells[1, c], cells[2, c]))
                )
                for c in range(2, 9)
            }
    if len(tables) != 2 or len({json.dumps(t, sort_keys=True) for t in tables.values()}) != 1:
        sys.exit(f"source table not found identically in both representations: {list(tables)}")
    return {"documents": list(tables), "metrics": next(iter(tables.values()))}


def correspondence(a, rows, contexts) -> tuple[list[dict], dict]:
    raw = {
        json.loads(x)["item_id"]: json.loads(x)
        for x in a.items.read_text(encoding="utf-8").splitlines()
    }
    item = raw[ITEM]
    digest = item_digest(reformulation_bounds.BenchmarkItem.model_validate(item))
    confirm = read(a.analysis_table)
    deferred = read(a.data / f"{L.DEFERRED_BATCH}/eval/observations.csv")
    inventory, checks = [], {}
    sel = [r for r in confirm if r["item_id"] == ITEM]
    for r in sel:
        inventory.append(
            {
                "campaign": "confirmatory",
                "arm": r["matrix_arm"],
                "representation": r["condition"],
                "variant": "original",
                "repeat": r["repeat_index"],
                "stage_b": r["stage_b_status"],
                "stage_c": r["stage_c_status"],
                "stage_c_basis": r["stage_c_basis"],
            }
        )
    checks[
        "confirmatory: 6 observations (2 representations x 3 repeats), same frozen item digest and publication"
    ] = len(sel) == 6 and all(
        r["item_sha256"] == digest and r["paper_id"] == L.expectations("item_exclusion")["paper_id"]
        for r in sel
    )
    ext = [r for r in rows if r["item_id"] == ITEM]
    ctx = [r for r in contexts["records"] if r["item_id"] == ITEM]
    for r in ext:
        inventory.append(
            {
                "campaign": "reformulation",
                "arm": "reformulation",
                "representation": r["condition"],
                "variant": r["variant"],
                "repeat": "1",
                "stage_b": r["stage_b_status"],
                "stage_c": r["stage_c_status"],
                "stage_c_basis": r["stage_c_basis"],
            }
        )
    checks["reformulation: 62 observations (1 original + 30 reformulations, 2 representations)"] = (
        len(ext) == 62 and Counter(r["variant"] for r in ext) == {"original": 2, "rewrite": 60}
    )
    checks["reformulation contexts carry the same frozen item digest and publication"] = len(
        ctx
    ) == 62 and all(
        r["item_sha256"] == digest and r["paper_id"] == L.expectations("item_exclusion")["paper_id"]
        for r in ctx
    )
    checks["reformulation original wording equals the frozen question"] = {
        r["question"] for r in ctx if r["variant"] == "original"
    } == {item["question"]}
    d = [r for r in deferred if r["item_id"] == ITEM]
    for r in d:
        inventory.append(
            {
                "campaign": "deferred_arms",
                "arm": r["arm"],
                "representation": r["representation"],
                "variant": "original",
                "repeat": r["repeat"],
                "stage_b": r["stage_b_status"],
                "stage_c": r.get("stage_c_status", ""),
                "stage_c_basis": r.get("stage_c_basis", ""),
            }
        )
    checks["deferred arms: item present with the same publication"] = bool(d) and all(
        r["paper_id"] == L.expectations("item_exclusion")["paper_id"] for r in d
    )
    mech = read(a.data / f"{L.MECHANISM}/integrated/mechanism_integrated_73.csv")
    absent = not any(r.get("item_id") == ITEM for r in mech)
    checks["mechanism cases carry item ids"] = all(r.get("item_id") for r in mech)
    prose = [x["source_text"] for k in ("jats_refs", "pdf_refs") for x in item[k]]
    x = L.expectations("item_exclusion")
    checks[x["prose_label"]] = all(x["prose_phrase"] in t.replace("­ ", "") for t in prose)
    table = source_table(a)
    m = table["metrics"]
    without, with_ = x["row_labels"]
    checks[x["table_label"]] = all(
        (float(m[metric][with_]) < float(m[metric][without]))
        if relation == "lt"
        else (float(m[metric][with_]) == float(m[metric][without]))
        for metric, relation in x["table_checks"]
    )
    if not all(checks.values()):
        sys.exit(jtext(checks))
    return inventory, {
        "checks": checks,
        "item_sha256": digest,
        "question": item["question"],
        "frozen_gold": item["gold"],
        "source_statements": prose,
        x["table_key"]: table,
        "in_mechanism_failure_set": not absent,
        "deferred_arm_observations": dict(Counter(r["arm"] for r in d)),
    }


def reform_summary(label: str, rows: list[dict], integ: list[dict], contexts: dict) -> dict:
    s = secondary(rows, integ, contexts, label)
    bounds = {
        name: reformulation_study.summarize(reformulation_bounds.impute(rows, fill))["outcomes"][
            "evidence"
        ]
        for name, fill in reformulation_bounds.SCENARIOS.items()
    }
    nested = {}
    for n in (10, 20):
        r = reformulation_integration.analysis(rows, contexts, f"{label}: nested N={n}", n)
        nested[str(n)] = r["paired_difference_jats_minus_pdf"]
    for k, r in s["rows"].items():
        if not agrees(independent_correct(r), s["scenarios"][k]):
            sys.exit(f"{label} {k}: independent correctness recomputation disagrees")
    ev = s["full"]["primary_frozen"]["paired_difference_jats_minus_pdf"]["evidence"]
    ind = reformulation_bounds.independent_diff(rows, None)
    if (
        abs(ind["mean"] - ev["mean_jats_minus_pdf"]) > 1e-12
        or ind["pairs"] != ev["paired_evaluable_rewrites"]
        or any(abs(x - y) > 1e-12 for x, y in zip(ind["ci"], ev["bootstrap_95"], strict=True))
    ):
        sys.exit(f"{label}: independent evidence recomputation disagrees")
    full = {k: {x: y for x, y in v.items() if x != "per_question"} for k, v in s["full"].items()}
    return {
        "label": label,
        "base_questions": len({r["item_id"] for r in rows}),
        "observations": len(rows),
        "analyses": full,
        "secondary_key_numbers": s["scenarios"],
        "ambiguous_extreme_bounds": s["ambiguous_extreme_bounds_independent_exact"],
        "ambiguous_extreme_assignments": s["ambiguous_extreme_assignment_scenarios"],
        "evidence_unresolved_bounds": bounds,
        "nested": nested,
        "audit_changes": s["changes"],
    }


def comparison_rows(sets: dict) -> list[dict]:
    out = []

    def add(version, scoring, quantity, rep, est, ci, num="", den=""):
        out.append(
            {
                "analysis_set": version,
                "scoring": scoring,
                "quantity": quantity,
                "representation": rep,
                "estimate": est,
                "ci_lo": "" if not ci else ci[0],
                "ci_hi": "" if not ci else ci[1],
                "numerator": num,
                "denominator": den,
            }
        )

    for version, s in sets.items():
        for scoring, full in s["analyses"].items():
            outcomes = ("evidence", "correct") if scoring == "primary_frozen" else ("correct",)
            for o in outcomes:
                d = full["paired_difference_jats_minus_pdf"][o]
                add(
                    version,
                    scoring,
                    f"paired_jats_minus_pdf_{o}",
                    "JATS-PDF_DOCLING",
                    d["mean_jats_minus_pdf"],
                    d["bootstrap_95"],
                    d["paired_evaluable_rewrites"],
                    d["planned_rewrites"],
                )
                for c in REPS:
                    w = full["question_weighted_rates"][f"{o}|{c}"]
                    add(
                        version,
                        scoring,
                        f"question_weighted_{o}",
                        c,
                        w["mean_of_question_rates"],
                        w["bootstrap_95"],
                        "",
                        w["base_questions"],
                    )
                    t = full["rate_table"][f"rewrite|{c}"]
                    k = t["stage_b_counts" if o == "evidence" else "stage_c_counts"].get(
                        "delivered" if o == "evidence" else "correct", 0
                    )
                    n = t[f"{o}_evaluable"]
                    add(version, scoring, f"rewrite_observation_{o}", c, k / n, None, k, n)
                    t = full["rate_table"][f"original|{c}"]
                    k = t["stage_b_counts" if o == "evidence" else "stage_c_counts"].get(
                        "delivered" if o == "evidence" else "correct", 0
                    )
                    n = t[f"{o}_evaluable"]
                    add(version, scoring, f"original_control_{o}", c, k / n, None, k, n)
                    x = full["original_control_comparison"][f"{o}|{c}"]
                    add(
                        version,
                        scoring,
                        f"rewrite_minus_original_{o}",
                        c,
                        x["mean_change_rewrite_minus_original"],
                        x["bootstrap_95"],
                        "",
                        x["base_questions"],
                    )
                    x = full["stability_pairwise_disagreement"][f"{o}|{c}"]
                    add(
                        version,
                        scoring,
                        f"pairwise_disagreement_{o}",
                        c,
                        x["mean_pairwise_disagreement"],
                        x["bootstrap_95"],
                        "",
                        x["base_questions"],
                    )
            e = s["secondary_key_numbers"][scoring]["evidence_vs_correctness"]
            add(
                version,
                scoring,
                "p_correct_delivered_minus_not",
                "both",
                e["difference"]["value"],
                e["difference"]["ci95"],
                f"{e['delivered']['correct']}/{e['delivered']['n']}",
                f"{e['not_delivered']['correct']}/{e['not_delivered']['n']}",
            )
        b = s["ambiguous_extreme_bounds"]
        add(
            version,
            "secondary_ambiguous_extremes",
            "paired_correct_point_estimate_range",
            "JATS-PDF_DOCLING",
            "",
            [b["lower_exact"], b["upper_exact"]],
            b["ambiguous_cells_in_evaluable_rewrite_pairs"],
            b["questions"],
        )
        for name, d in s["evidence_unresolved_bounds"].items():
            add(
                version,
                name,
                "paired_jats_minus_pdf_evidence",
                "JATS-PDF_DOCLING",
                d["mean_jats_minus_pdf"],
                d["bootstrap_95"],
                d["paired_evaluable_rewrites"],
                d["planned_rewrites"],
            )
        for n, d in s["nested"].items():
            for o in ("evidence", "correct"):
                add(
                    version,
                    f"nested_N{n}",
                    f"paired_jats_minus_pdf_{o}",
                    "JATS-PDF_DOCLING",
                    d[o]["mean_jats_minus_pdf"],
                    d[o]["bootstrap_95"],
                    d[o]["paired_evaluable_rewrites"],
                    d[o]["planned_rewrites"],
                )
    return out


def sensitivity(a) -> None:
    S = a.data / f"{L.MECHANISM}/closure/source_inconsistency"
    rows, contexts, _ = load(a)
    amended = a.data / f"{L.MECHANISM}/closure/audit"
    if not json.loads((amended / "validation.json").read_bytes())["all_pass"]:
        sys.exit("amended audit has not validated")
    integ = read(amended / "audit_integrated_observations.csv")
    inventory, record = correspondence(a, rows, contexts)
    kept = [r for r in rows if r["item_id"] != ITEM]
    kept_integ = [r for r in integ if r["item_id"] != ITEM]
    sets = {
        "all_24_questions": reform_summary("all questions", rows, integ, contexts),
        "item_excluded_23_questions": reform_summary("item excluded", kept, kept_integ, contexts),
    }
    reform = json.loads((a.data / f"{L.REFORMULATION}/statistical_summary_n30.json").read_bytes())
    full = sets["all_24_questions"]["analyses"]["primary_frozen"]
    if any(
        json.loads(reformulation_study.dump(full[k])) != reform[k]
        for k in (
            "rate_table",
            "paired_difference_jats_minus_pdf",
            "question_weighted_rates",
            "original_control_comparison",
            "evidence_by_correctness_descriptive",
        )
    ):
        sys.exit("all-question analysis does not reproduce reformulation integration")
    write(S / "item_exclusion_definition.json", jtext(definition()))
    write(S / "item_observation_inventory.csv", csv_text(inventory))
    write(S / "item_correspondence.json", jtext(record))
    write(S / "reformulation_full_and_excluded.json", reformulation_study.dump(sets))
    write(S / "reformulation_sensitivity_table.csv", csv_text(comparison_rows(sets)))
    print(
        jtext(
            {
                "checks": record["checks"],
                "excluded": {
                    "questions": sets["item_excluded_23_questions"]["base_questions"],
                    "observations": len(kept),
                    "audit_rows_removed": len(integ) - len(kept_integ),
                },
            }
        )
    )


def main(argv=None):
    data = L.EXTENSION_DATA
    rd = L.ORIGINAL_DATA
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=("provenance", "amend", "sensitivity"))
    p.add_argument("--data", type=Path, default=data)
    p.add_argument("--items", type=Path, default=rd / "benchmark/releases/benchmark_v1/items.jsonl")
    p.add_argument(
        "--analysis-table",
        type=Path,
        default=rd
        / "evaluation/final_test/stage_a_published_seed20261124/analysis/analysis_table/drv_9b50643706ddbab70c4fe5c274a1ef83c5a95784d44d2730ef2365abe6945ff1.csv",
    )
    p.add_argument("--amendment", type=Path, help="approved amendment JSON (required by `amend`)")
    a = p.parse_args(argv)
    if a.step == "amend" and a.amendment is None:
        p.error("amend requires --amendment")
    {"provenance": provenance, "amend": amend, "sensitivity": sensitivity}[a.step](a)


if __name__ == "__main__":
    main()
