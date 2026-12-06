"""Evidence-loss mechanism analysis: validate the approved mechanism decisions (keys closed), then unmask, join and describe.

  validate   approval package, provenance, vocabulary, consistency, evidence handles -> <mechanism>/validation/, <mechanism>/frozen/
             Never opens a *_DO_NOT_OPEN_BEFORE_DECISIONS directory and never reads the analysis table.
  analyze    requires a passing validation; opens the keys, joins the original confirmatory records and writes
             descriptive tables -> <mechanism>/{integrated,tables,units,examples}/

No scientific judgment is created or changed here. Historical artifacts are read only.
"""

import argparse
import csv
import hashlib
import io
import json
import re
import sys
from collections import Counter
from pathlib import Path

import locations as L

REPS = ("JATS", "PDF_DOCLING")
ZIP_SHA = "9c12ae63dd8d90f8384b84da3a49b26e6cfe54b4f7a321c7d08c0440ec75899c"
FINAL_SHA = "419b8a37b0466b75097b9a80522df2bd17e9d90c4fa10573789b33357d2cf3ae"
TABLE_SHA = "e938318c896c39d7f3d9f85b7dae0c01453b1a161b2027a7b96a94f43f2b4939"
FINAL = "mechanism_all_73_approved.csv"
BGE_LIMIT = 384
STAGES = ("canonical", "index", "retrieval", "assembly", "rendering_faithfulness", "not_determined")
FLAGS = (
    "F1_canonical_not_indexed",
    "F2_oversized_exclusion_affects_required_evidence",
    "F3_indexed_not_retrieved",
    "F4_retrieved_excluded_at_assembly",
    "F5_incomplete_or_distributed_mse",
    "F6_unfaithful_evidence",
    "F7_other_interacting",
    "F8_unresolved_insufficient_diagnostic_evidence",
)
SCOPES = ("all_routes_lost", "some_route_lost_other_route_indexed", "not_applicable", "uncertain")
HANDLE = re.compile(r"(?<![\w-])(D-[0-9a-f]{6}|[ku][0-9a-f]{7}|s[0-9a-f]{10})(?![0-9a-f])")
SCIENCE = (
    "case_id",
    "set_route_summary",
    *FLAGS,
    "F2_scope",
    "earliest_verified_failure_stage",
    "sufficient_indexed_evidence_ruled_out",
    "confidence",
)


def sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sha(t: str) -> str:
    return hashlib.sha256(t.encode()).hexdigest()


def read(p: Path) -> list[dict]:
    with open(p, encoding="utf-8", newline="") as h:
        return list(csv.DictReader(h))


def write(path: Path, text: str) -> None:
    """Write once; an identical rerun is accepted, a differing one is refused."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != text.encode():
            sys.exit(f"refusing to overwrite differing output: {path}")
        return
    path.write_bytes(text.encode())


def csv_text(rows: list[dict]) -> str:
    fields = list(dict.fromkeys(k for r in rows for k in r))
    b = io.StringIO()
    w = csv.DictWriter(b, fields, restval="", lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return b.getvalue()


def jtext(v) -> str:
    return json.dumps(v, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def record_hashes(md: str) -> list[tuple[str, str]]:
    return re.findall(r"(?m)^- `([^`]+)`: `([0-9a-f]+)`", md)


def consistency_errors(r: dict) -> list[str]:
    """Vocabulary and rubric-level consistency of one decision row. Reports; never repairs."""
    e = []
    for f in FLAGS:
        if r[f] not in ("yes", "no", "uncertain"):
            e.append(f"{f} value {r[f]!r}")
    stage, scope, f2, ruled = (
        r["earliest_verified_failure_stage"],
        r["F2_scope"],
        r["F2_oversized_exclusion_affects_required_evidence"],
        r["sufficient_indexed_evidence_ruled_out"],
    )
    if stage not in STAGES:
        e.append(f"stage {stage!r}")
    if scope not in SCOPES:
        e.append(f"scope {scope!r}")
    if ruled not in ("yes", "no", "cannot_rule_out"):
        e.append(f"ruled_out {ruled!r}")
    if r["confidence"] not in ("high", "medium", "low"):
        e.append(f"confidence {r['confidence']!r}")
    if scope in ("all_routes_lost", "some_route_lost_other_route_indexed") and f2 != "yes":
        e.append("established F2 scope without F2=yes")
    if scope == "not_applicable" and f2 == "yes":
        e.append("F2=yes with scope not_applicable")
    if ruled == "cannot_rule_out" and stage in ("canonical", "index"):
        e.append("index/canonical stage while a sufficient indexed route is not ruled out")
    if stage == "index" and (
        scope != "all_routes_lost" or ruled != "yes" or r["F1_canonical_not_indexed"] != "yes"
    ):
        e.append("index stage without all_routes_lost / ruled_out=yes / F1=yes")
    if scope == "all_routes_lost" and ruled != "yes":
        e.append("all_routes_lost while sufficient indexed evidence not ruled out")
    if scope == "some_route_lost_other_route_indexed" and ruled != "no":
        e.append("surviving route recorded but ruled_out is not 'no'")
    if stage == "assembly" and (r["F4_retrieved_excluded_at_assembly"] != "yes" or ruled != "no"):
        e.append("assembly stage without F4=yes / indexed route present")
    if stage == "not_determined" and scope == "all_routes_lost":
        e.append("not_determined with all_routes_lost")
    return e


# --------------------------------------------------------------------------- documents ----


def document_units(pkg: Path, doc: str) -> dict:
    """handle -> (kind, tokens, text) for excluded units; chunk handle -> tokens."""
    excl = (pkg / "documents" / f"{doc}.excluded.md").read_text(encoding="utf-8")
    units = {}
    for m in re.finditer(
        r"(?ms)^## (u[0-9a-f]{7}) (\S+) \((\d+) BGE tokens\)\n\n(`{3,})text\n(.*?)\n\4$", excl
    ):
        units[m[1]] = (m[2], int(m[3]), m[5])
    head = re.search(r"complete \((\d+)\)", excl)
    if len(units) != int(head[1]):
        sys.exit(f"{doc}: parsed {len(units)} excluded units, header says {head[1]}")
    index = (pkg / "documents" / f"{doc}.index.md").read_text(encoding="utf-8")
    chunks = {
        m[1]: int(m[2]) for m in re.finditer(r"(?m)^## (k[0-9a-f]{7}) \((\d+) BGE tokens\)$", index)
    }
    smap = {r["source_handle"] for r in read(pkg / "documents" / f"{doc}.source_map.csv")}
    return {"units": units, "chunks": chunks, "sources": smap}


def cases_of(pkg: Path) -> dict:
    """case id -> document, question, ranked table, from the masked batch files."""
    out = {}
    for b in sorted(pkg.glob("batch_*/cases.md")):
        text = b.read_text(encoding="utf-8")
        starts = [(m.start(), m[1]) for m in re.finditer(r"(?m)^## (E-[0-9a-f]{8})$", text)]
        for (a, cid), (z, _) in zip(starts, [*starts[1:], (len(text), "")]):
            body = text[a:z]
            head = body.split("### Complete original assembled context")[0]
            top = {
                m[2]: (int(m[1]), m[3])
                for m in re.finditer(
                    r"(?m)^\| (\d+) \| `(k[0-9a-f]{7})` \| \S+ \| \d+ \| (\w+) \|", head
                )
            }
            out[cid] = {
                "document": re.search(r"Document: `(D-[0-9a-f]{6})`", body)[1],
                "question": re.search(r"(?m)^\*\*Question:\*\* (.*)$", body)[1],
                "top": top,
                "batch": b.parent.name,
            }
    return out


def cited_units(row: dict) -> list[str]:
    """Relevant excluded units of a case: the u-handles the approved route summary cites, in order."""
    return list(dict.fromkeys(h for h in HANDLE.findall(row["set_route_summary"]) if h[0] == "u"))


def claim_checks(row: dict, case: dict, doc: dict) -> tuple[list[str], Counter]:
    errors, n = [], Counter()
    text = row["set_route_summary"] + " " + row["notes"]
    for h in HANDLE.findall(text):
        n["handles"] += 1
        ok = (
            h == case["document"]
            if h[0] == "D"
            else h in doc["chunks"]
            if h[0] == "k"
            else h in doc["sources"]
            if h[0] == "s"
            else h in doc["units"]
        )
        if not ok:
            errors.append(f"unresolved handle {h}")
    for u in cited_units(row):
        if u in doc["units"] and doc["units"][u][1] <= BGE_LIMIT:
            errors.append(f"{u} not over the limit")
    # token claims written next to a handle
    for m in re.finditer(
        r"\b(u[0-9a-f]{7})(?:,? \(| )(\d+)(?:[ -])(?:BGE )?tokens?\b|\b(u[0-9a-f]{7}) \((\d+)-token",
        text,
    ):
        u, t = (m[1], m[2]) if m[1] else (m[3], m[4])
        n["token_claims"] += 1
        if u in doc["units"] and doc["units"][u][1] != int(t):
            errors.append(f"{u} token claim {t} != {doc['units'][u][1]}")
    # rank / disposition claims written next to a chunk handle
    for m in re.finditer(
        r"\b(k[0-9a-f]{7}) \(?rank (\d+)(?:,? (included|nonfitting|not_processed|duplicate))?", text
    ):
        n["rank_claims"] += 1
        got = case["top"].get(m[1])
        if got is None or got[0] != int(m[2]) or (m[3] and got[1] != m[3]):
            errors.append(f"{m[1]} rank/disposition claim ({m[2]}, {m[3]}) != {got}")
    for m in re.finditer(r"\b[Ii]ncluded (k[0-9a-f]{7})\b", text):
        n["included_claims"] += 1
        if case["top"].get(m[1], (0, None))[1] != "included":
            errors.append(f"{m[1]} claimed included; recorded {case['top'].get(m[1])}")
    return errors, n


# ---------------------------------------------------------------------------- validate ----


def validate(a) -> None:
    P, pkg = a.data / f"{L.MECHANISM}", a.data / f"{L.DIAGNOSTICS}/mechanism/reviewer_supplemented"
    appr = P / "review/approved_package"
    checks, detail = {}, {}

    def ck(name, ok, info=None):
        checks[name] = bool(ok)
        if info is not None:
            detail[name] = info

    ck("archive sha256", sha_file(P / "review/mechanism_final_review_package.zip") == ZIP_SHA)
    man = [
        ln.split()
        for ln in (appr / "mechanism_final_review_SHA256SUMS").read_text().splitlines()
        if ln.strip()
    ]
    ck(
        "internal manifest: 24 entries, all match",
        len(man) == 24 and all(sha_file(appr / n) == h for h, n in man),
    )
    ck("final approved csv sha256", sha_file(appr / FINAL) == FINAL_SHA)
    ck(
        "approved equals consolidated proposal (bytes)",
        (appr / FINAL).read_bytes()
        == (appr / "mechanism_all_73_consistency_review_proposed.csv").read_bytes(),
    )
    final = read(appr / FINAL)
    template = read(pkg / "decision_template.csv")
    order = [r["case_id"] for r in template]
    ck(
        "73 unique case ids in template order",
        [r["case_id"] for r in final] == order and len(set(order)) == 73,
    )
    ck(
        "reviewer package matches its own manifest",
        all(
            sha_file(pkg / n) == h
            for h, n in (ln.split("  ", 1) for ln in (pkg / "SHA256SUMS").read_text().splitlines())
        ),
    )

    # batches and provenance
    initial, record_notes = [], {}
    member_ok, member_n, unretained = True, 0, set()
    for i in range(1, 7):
        b = f"mechanism_batch_{i:02d}"
        rec = (appr / f"{b}_review_record.md").read_text(encoding="utf-8")
        ck(
            f"batch {i:02d} approved equals proposed",
            (appr / f"{b}_approved.csv").read_bytes() == (appr / f"{b}_proposed.csv").read_bytes(),
        )
        rows = read(appr / f"{b}_approved.csv")
        ck(
            f"batch {i:02d} ids equal its reviewer template",
            [r["case_id"] for r in rows]
            == [r["case_id"] for r in read(pkg / f"batch_{i:02d}/decision_template.csv")],
        )
        initial += rows
        q = re.search(r"(?m)^Exact researcher approval: “(.*)”$", rec)
        record_notes[f"batch_{i:02d}"] = {
            "record_sha256": sha_file(appr / f"{b}_review_record.md"),
            "quoted_approval": q and q[1],
            "date_line": re.search(r"(?m)^Date: (.*)$", rec)[1],
        }
        for name, h in record_hashes(rec):
            local = {
                "README(4).md": pkg / "README.md",
                "RUBRIC(1).md": appr / "RUBRIC(1).md",
                "MASKING_DISCLOSURE.md": appr / "MASKING_DISCLOSURE.md",
            }.get(name)
            if local is None:
                local = next(
                    (
                        p
                        for p in (appr / name, pkg / f"batch_{i:02d}" / name, pkg / name)
                        if p.is_file()
                    ),
                    None,
                )
            if local is None:
                unretained.add(name)
                continue
            member_n += 1
            if sha_file(local) != h:
                member_ok = False
                detail.setdefault("record hash mismatches", []).append(f"batch {i:02d} {name}")
    ck(
        "every hash in the six batch records that has a retained file matches it",
        member_ok,
        {"hashes_checked": member_n, "listed_but_not_retained": sorted(unretained)},
    )
    ck(
        "each batch record quotes a researcher approval",
        all(v["quoted_approval"] for v in record_notes.values()),
        record_notes,
    )
    ck(
        "rubric and disclosure in the approval package equal the reviewer package",
        sha_file(appr / "RUBRIC(1).md") == sha_file(pkg / "RUBRIC.md")
        and sha_file(appr / "MASKING_DISCLOSURE.md") == sha_file(pkg / "MASKING_DISCLOSURE.md"),
    )
    frec = (appr / "mechanism_final_review_record.md").read_text(encoding="utf-8")
    fh = record_hashes(frec)
    ck(
        "final review record hashes match",
        len(fh) >= 15 and all(sha_file(appr / n) == h for n, h in fh),
        len(fh),
    )
    ck(
        "final record quotes researcher approval of csv and amendment",
        "Researcher approval, verbatim:" in frec
        and "mechanism_consistency_review_amendment.md" in frec,
    )

    # initial -> final
    ck("batches concatenate to template order", [r["case_id"] for r in initial] == order)
    ic = Counter(r["earliest_verified_failure_stage"] for r in initial)
    fc = Counter(r["earliest_verified_failure_stage"] for r in final)
    ck(
        "initial counts index 54 / assembly 4 / not_determined 15",
        ic == {"index": 54, "assembly": 4, "not_determined": 15},
        dict(ic),
    )
    ck(
        "final counts index 62 / assembly 4 / not_determined 7",
        fc == {"index": 62, "assembly": 4, "not_determined": 7},
        dict(fc),
    )
    sci, notes_only, same = [], [], 0
    for n, (x, y) in enumerate(zip(initial, final, strict=True), 1):
        d = [k for k in x if x[k] != y[k]]
        if set(d) & set(SCIENCE):
            sci.append(n)
        elif d:
            notes_only.append(n) if d == ["notes"] else sci.append(n)
        else:
            same += 1
    # case positions (1-based) named in the amendment record: private expectations
    expected = L.expectations("evidence_loss_amendment")
    AMENDED, NOTES_ONLY = tuple(expected["amended"]), tuple(expected["notes_only"])
    ck(expected["amended_label"], tuple(sci) == AMENDED, sci)
    ck(expected["notes_label"], tuple(notes_only) == NOTES_ONLY, notes_only)
    ck("62 rows unchanged", same == 62, same)
    amend = (appr / "mechanism_consistency_review_amendment.md").read_text(encoding="utf-8")
    ck(
        "amendment record names exactly the amended cases",
        [
            (int(n), c)
            for n, c in re.findall(
                r"(?m)^- Case (\d+) \((E-\w+)\): `not_determined` → `index`", amend
            )
        ]
        == [(n, order[n - 1]) for n in AMENDED],
    )
    retained = [(int(n), c) for n, c in re.findall(r"(?m)^- Case (\d+) \((E-\w+)\): (?!`)", amend)]
    ck(
        "amendment record's seven retained undetermined cases equal the final ones",
        [c for _, c in retained]
        == [r["case_id"] for r in final if r["earliest_verified_failure_stage"] == "not_determined"]
        and all(order[n - 1] == c for n, c in retained),
    )
    ck(
        "reviewer and decided_utc blank (approval lives in the records)",
        all(not r["reviewer"] and not r["decided_utc"] for r in final),
    )

    errs = {r["case_id"]: consistency_errors(r) for r in final}
    errs = {k: v for k, v in errs.items() if v}
    ck("vocabulary and internal consistency", not errs, errs)

    cases = cases_of(pkg)
    ck("73 cases parsed from batch files", set(cases) == set(order))
    docs, claim_err, n = {}, {}, Counter()
    for r in final:
        c = cases[r["case_id"]]
        doc = docs.setdefault(c["document"], document_units(pkg, c["document"]))
        e, k = claim_checks(r, c, doc)
        n += k
        if e:
            claim_err[r["case_id"]] = e
    ck(
        "all cited handles resolve; unit, token, rank and disposition claims agree",
        not claim_err,
        {"checked": dict(n), "errors": claim_err},
    )
    ck(
        "every excluded unit in every supplied document exceeds 384 BGE tokens",
        all(t > BGE_LIMIT for d in docs.values() for _, t, _ in d["units"].values()),
    )
    ck(
        "F2 yes/uncertain-scope cases cite an excluded unit",
        all(
            cited_units(r)
            for r in final
            if r["F2_oversized_exclusion_affects_required_evidence"] == "yes"
        ),
    )

    ok = all(checks.values())
    receipt = {
        "all_pass": ok,
        "n_checks": len(checks),
        "n_pass": sum(checks.values()),
        "checks": checks,
        "detail": detail,
        "keys_opened": False,
        "provenance_limits": [
            "approval records are AI-assistant-written documents quoting the researcher; they are hash-consistent with the files but carry no signature or per-case timestamp",
            "review-input zip files listed in the batch records are not retained locally; their listed members were checked against the retained reviewer package where names match",
            "claim checks cover handles and explicitly written token/rank/disposition statements, not free-text scientific assertions",
        ],
    }
    write(P / "validation/decision_validation.json", jtext(receipt))
    print(f"validation: {receipt['n_pass']}/{receipt['n_checks']} pass")
    if not ok:
        sys.exit(jtext({k: detail.get(k) for k, v in checks.items() if not v}))
    for name in (
        FINAL,
        "mechanism_consistency_review_amendment.md",
        "mechanism_final_review_record.md",
    ):
        write(P / "frozen" / name, (appr / name).read_bytes().decode("utf-8"))


# ----------------------------------------------------------------------------- analyze ----


def prop(n: int, d: int) -> float | str:
    return round(n / d, 4) if d else ""


def table_rows(rows: list[dict], values: tuple, key: str, eligible: dict) -> list[dict]:
    out = []
    for rep in (*REPS, "ALL"):
        sub = [r for r in rows if rep in ("ALL", r["representation"])]
        c = Counter(r[key] for r in sub)
        for v in values:
            out.append(
                {
                    "representation": rep,
                    "category": v,
                    "count": c[v],
                    "confirmed_failures": len(sub),
                    "proportion_of_confirmed_failures": prop(c[v], len(sub)),
                    "eligible_questions": eligible[rep],
                    "proportion_of_eligible_observations": prop(c[v], eligible[rep]),
                }
            )
    return out


def analyze(a) -> None:
    P, D = a.data / f"{L.MECHANISM}", a.data
    receipt = json.loads((P / "validation/decision_validation.json").read_bytes())
    if not receipt["all_pass"]:
        sys.exit("validation has not passed")
    pkg, mech = (
        D / f"{L.DIAGNOSTICS}/mechanism/reviewer_supplemented",
        D / f"{L.DIAGNOSTICS}/mechanism",
    )
    final = {r["case_id"]: r for r in read(P / "frozen" / FINAL)}
    if sha_file(P / "frozen" / FINAL) != FINAL_SHA:
        sys.exit("frozen decisions changed")
    rd = a.original / "evaluation/final_test/stage_a_published_seed20261124"
    (table_path,) = (rd / "analysis/analysis_table").glob("drv_9b50643706*.csv")
    checks = {"analysis table sha256": sha_file(table_path) == TABLE_SHA}
    table = [r for r in read(table_path) if r["repeat_index"] == "1"]
    obs = {(r["item_id"], r["condition"]): r for r in table}
    items = {r["item_id"] for r in table}
    checks["610 observations, 305 items x 2 representations"] = (
        len(table) == len(obs) == 610 and len(items) == 305
    )

    # ---- keys (opened only here, after validation)
    key_dir = mech / "supplement_key_unmasked_DO_NOT_OPEN_BEFORE_DECISIONS"
    skey = {r["case_id"]: r for r in read(key_dir / "case_key.csv")}
    mkey = {
        r["case_id"]: r
        for r in read(
            mech / "mechanism_key_unmasked_DO_NOT_OPEN_BEFORE_DECISIONS/mechanism_key.csv"
        )
    }
    dkey = {r["document_id"]: r for r in read(key_dir / "document_key.csv")}
    hkey = {r["handle"]: r["full_id"] for r in read(key_dir / "handle_key.csv")}
    fail = {
        "E-" + sha(f"mech|{r['item_id']}|{r['condition']}")[:8]: r
        for r in table
        if r["evidence_delivered"] == "no"
    }
    checks["73 reviewed ids = 73 confirmed Stage B failures (hash-derived)"] = (
        set(fail) == set(final) and len(fail) == 73
    )
    checks["both retained keys agree with the independent derivation"] = all(
        (
            skey[c]["item_id"],
            mkey[c]["item_id"],
            mkey[c]["representation"],
            dkey[skey[c]["document_id"]]["representation"],
            dkey[skey[c]["document_id"]]["paper_id"],
        )
        == (r["item_id"], r["item_id"], r["condition"], r["condition"], r["paper_id"])
        for c, r in fail.items()
    )
    by_rep = Counter(r["condition"] for r in fail.values())
    checks["52 JATS and 21 PDF_DOCLING"] = by_rep == {"JATS": 52, "PDF_DOCLING": 21}
    unresolved = Counter(
        r["condition"] for r in table if r["evidence_delivered"] == "non_evaluable"
    )
    checks["26 unresolved Stage B observations kept outside"] = sum(unresolved.values()) == 26
    if not all(checks.values()):
        sys.exit(jtext(checks))

    cases = cases_of(pkg)
    context = {
        (r["item_id"], r["representation"]): r
        for r in read(D / f"{L.DIAGNOSTICS}/index/context_utilization_by_context.csv")
    }
    census = read(D / f"{L.DIAGNOSTICS}/index/excluded_units.csv")
    census_by = {(r["representation"], r["unit_id"]): r for r in census}

    # ---- integrated cases and excluded units
    integrated, refs, docs = [], [], {}
    for cid, d in final.items():
        o, c = fail[cid], cases[cid]
        rep = o["condition"]
        doc = docs.setdefault(c["document"], document_units(pkg, c["document"]))
        units = cited_units(d)
        ctx = context[o["item_id"], rep]
        omitted = [
            h
            for h in HANDLE.findall(d["set_route_summary"])
            if h[0] == "k" and c["top"].get(h, (0, "included"))[1] != "included"
        ]
        over = [doc["units"][u][1] - BGE_LIMIT for u in units]
        integrated.append(
            {
                "case_id": cid,
                "item_id": o["item_id"],
                "paper_id": o["paper_id"],
                "representation": rep,
                "answer_class": o["answer_class"],
                **{
                    k: d[k]
                    for k in (
                        "earliest_verified_failure_stage",
                        *FLAGS,
                        "F2_scope",
                        "sufficient_indexed_evidence_ruled_out",
                        "confidence",
                    )
                },
                "stage_a_label": o["stage_a_label"],
                "stage_b_status": o["stage_b_status"],
                "stage_c_status": o["stage_c_status"],
                "stage_c_reason": o["stage_c_reason"],
                "stage_c_basis": o["stage_c_basis"],
                "answer_correct": o["answer_correct"],
                "completion_kind": o["completion_kind"],
                "cited_excluded_units": " ".join(units),
                "n_cited_excluded_units": len(units),
                "smallest_cited_over_limit_by": min(over) if over else "",
                "cited_not_included_retrieved_chunks": " ".join(
                    f"{h}@{c['top'][h][0]}:{c['top'][h][1]}" for h in dict.fromkeys(omitted)
                ),
                "context_tokens": ctx["context_tokens"],
                "unused_budget_tokens": ctx["unused_tokens"],
                "included_chunks": ctx["included_chunks"],
                "first_nonfitting_rank": ctx["first_nonfitting_rank"],
                "context_stop_reason": ctx["stop_reason"],
                "stage_b_artifact": o["stage_b_artifact"],
                "context_artifact": o["context_artifact"],
                "set_route_summary": d["set_route_summary"],
                "notes": d["notes"],
            }
        )
        for pos, u in enumerate(units):
            kind, tokens, text = doc["units"][u]
            full = hkey[u]
            cen = census_by[rep, full]
            if (cen["paper_id"], cen["unit_kind"], int(cen["bge_tokens_context_plus_text"])) != (
                o["paper_id"],
                kind,
                tokens,
            ):
                sys.exit(f"{u}: census disagrees with the reviewer document")
            refs.append(
                {
                    "representation": rep,
                    "paper_id": o["paper_id"],
                    "unit_handle": u,
                    "unit_id": full,
                    "unit_kind": kind,
                    "bge_tokens": tokens,
                    "over_limit_by": tokens - BGE_LIMIT,
                    "case_id": cid,
                    "item_id": o["item_id"],
                    "citation_order": pos + 1,
                    "case_stage": d["earliest_verified_failure_stage"],
                    "case_F2_scope": d["F2_scope"],
                    "table_serialization": "[table structure=" in text,
                    "tex_or_mathml_markup": bool(
                        re.search(r"\\documentclass|\\usepackage|\\begin\{|<mml:|<math\b", text)
                    ),
                }
            )
    integrated.sort(key=lambda r: list(final).index(r["case_id"]))
    unit_rows = []
    for rep, uid in sorted({(r["representation"], r["unit_id"]) for r in refs}):
        s = [r for r in refs if (r["representation"], r["unit_id"]) == (rep, uid)]
        scopes = {r["case_F2_scope"] for r in s}
        unit_rows.append(
            {
                k: s[0][k]
                for k in (
                    "representation",
                    "paper_id",
                    "unit_handle",
                    "unit_id",
                    "unit_kind",
                    "bge_tokens",
                    "over_limit_by",
                    "table_serialization",
                    "tex_or_mathml_markup",
                )
            }
            | {
                "n_cases_citing": len(s),
                "case_ids": " ".join(r["case_id"] for r in s),
                "item_ids_distinct": len({r["item_id"] for r in s}),
                "strongest_case_scope": next(
                    x
                    for x in (
                        "all_routes_lost",
                        "some_route_lost_other_route_indexed",
                        "uncertain",
                        "not_applicable",
                    )
                    if x in scopes
                ),
            }
        )

    eligible = {"JATS": 305, "PDF_DOCLING": 305, "ALL": 610}
    # ---- 4.1 stages
    stage = table_rows(integrated, STAGES, "earliest_verified_failure_stage", eligible)
    full305 = []
    for rep in REPS:
        c = Counter(
            r["earliest_verified_failure_stage"] for r in integrated if r["representation"] == rep
        )
        dl = sum(r["condition"] == rep and r["evidence_delivered"] == "yes" for r in table)
        parts = [
            ("stage_b_delivered", dl),
            *((f"confirmed_failure:{s}", c[s]) for s in STAGES),
            ("stage_b_unresolved_not_mechanism_reviewed", unresolved[rep]),
        ]
        full305 += [
            {
                "representation": rep,
                "observation_category": k,
                "count": v,
                "eligible_questions": 305,
                "proportion": prop(v, 305),
            }
            for k, v in parts
        ]
        checks[f"{rep} eligible partition sums to 305"] = sum(v for _, v in parts) == 305
    # ---- 4.2 flags
    flags = []
    for f in FLAGS:
        flags += [
            {"flag": f} | r for r in table_rows(integrated, ("yes", "no", "uncertain"), f, eligible)
        ]
    derived = {
        "verified_relevant_passage_exclusion": lambda r: r[FLAGS[1]] == "yes",
        "all_identified_sufficient_indexed_routes_excluded": lambda r: (
            r["F2_scope"] == "all_routes_lost"
        ),
        "relevant_exclusion_with_surviving_sufficient_indexed_route": lambda r: (
            r["F2_scope"] == "some_route_lost_other_route_indexed"
        ),
        "relevant_exclusion_scope_uncertain": lambda r: r["F2_scope"] == "uncertain",
        "partial_or_distributed_evidence_F5_yes": lambda r: r[FLAGS[4]] == "yes",
        "assembly_omission_F4_yes": lambda r: r[FLAGS[3]] == "yes",
        "F4_yes_within_index_stage": lambda r: (
            r[FLAGS[3]] == "yes" and r["earliest_verified_failure_stage"] == "index"
        ),
        "F4_yes_as_assembly_stage": lambda r: (
            r[FLAGS[3]] == "yes" and r["earliest_verified_failure_stage"] == "assembly"
        ),
        "F4_yes_within_not_determined": lambda r: (
            r[FLAGS[3]] == "yes" and r["earliest_verified_failure_stage"] == "not_determined"
        ),
        "F3_yes_indexed_not_retrieved": lambda r: r[FLAGS[2]] == "yes",
        "index_stage_with_F5_partial_or_distributed": lambda r: (
            r[FLAGS[4]] == "yes" and r["earliest_verified_failure_stage"] == "index"
        ),
    }
    distinct = []
    for name, fn in derived.items():
        marked = [r | {"_m": "yes" if fn(r) else "no"} for r in integrated]
        distinct += [
            {"distinction": name} | r for r in table_rows(marked, ("yes",), "_m", eligible)
        ]
    co = [
        {"representation": rep, "stage": s, "flag_pattern_F1_to_F8": pat, "cases": n}
        for (rep, s, pat), n in sorted(
            Counter(
                (
                    r["representation"],
                    r["earliest_verified_failure_stage"],
                    "".join(r[f][0] for f in FLAGS),
                )
                for r in integrated
            ).items()
        )
    ]
    conf = [
        {"representation": rep, "stage": s, "confidence": c, "cases": n}
        for (rep, s, c), n in sorted(
            Counter(
                (r["representation"], r["earliest_verified_failure_stage"], r["confidence"])
                for r in integrated
            ).items()
        )
    ]

    # ---- 4.3 matched items
    mech_of = {
        (r["item_id"], r["representation"]): r["earliest_verified_failure_stage"]
        for r in integrated
    }

    def state(i, rep):
        v = obs[i, rep]["evidence_delivered"]
        return (
            "delivered"
            if v == "yes"
            else "unresolved"
            if v == "non_evaluable"
            else "failure:" + mech_of[i, rep]
        )

    matched = [
        {
            "item_id": i,
            "paper_id": obs[i, "JATS"]["paper_id"],
            "answer_class": obs[i, "JATS"]["answer_class"],
            "JATS": state(i, "JATS"),
            "PDF_DOCLING": state(i, "PDF_DOCLING"),
            "JATS_case_id": next(
                (
                    r["case_id"]
                    for r in integrated
                    if (r["item_id"], r["representation"]) == (i, "JATS")
                ),
                "",
            ),
            "PDF_DOCLING_case_id": next(
                (
                    r["case_id"]
                    for r in integrated
                    if (r["item_id"], r["representation"]) == (i, "PDF_DOCLING")
                ),
                "",
            ),
            "JATS_correct": obs[i, "JATS"]["answer_correct"],
            "PDF_DOCLING_correct": obs[i, "PDF_DOCLING"]["answer_correct"],
        }
        for i in sorted(items)
    ]
    cross = [
        {"JATS": x, "PDF_DOCLING": y, "items": n}
        for (x, y), n in sorted(Counter((m["JATS"], m["PDF_DOCLING"]) for m in matched).items())
    ]
    pairs = [m for m in matched if "unresolved" not in (m["JATS"], m["PDF_DOCLING"])]
    rd_val = sum(
        (m["JATS"] == "delivered") - (m["PDF_DOCLING"] == "delivered") for m in pairs
    ) / len(pairs)
    checks["published paired complete-case evidence estimate reproduced (288 pairs, -11.81 pp)"] = (
        len(pairs) == 288 and abs(rd_val + 0.11805555555555555) < 1e-12
    )
    paired = []
    for group, keep, side in (
        (
            "JATS_failed_PDF_delivered",
            lambda m: m["JATS"] != "delivered" and m["PDF_DOCLING"] == "delivered",
            ("JATS",),
        ),
        (
            "PDF_failed_JATS_delivered",
            lambda m: m["PDF_DOCLING"] != "delivered" and m["JATS"] == "delivered",
            ("PDF_DOCLING",),
        ),
        ("both_failed", lambda m: "delivered" not in (m["JATS"], m["PDF_DOCLING"]), REPS),
    ):
        sub = [m for m in pairs if keep(m)]
        for rep in side:
            c = Counter(m[rep].split(":")[1] for m in sub)
            paired += [
                {
                    "paired_group": group,
                    "failing_side": rep,
                    "stage": s,
                    "pairs": c[s],
                    "pairs_in_group": len(sub),
                }
                for s in STAGES
            ]
    contrast = []
    count = {
        (rep, s): sum(
            r["representation"] == rep and r["earliest_verified_failure_stage"] == s
            for r in integrated
        )
        for rep in REPS
        for s in STAGES
    }
    for scope, den, source in (
        ("all eligible observations (305 per representation)", {r: 305 for r in REPS}, None),
        ("paired complete cases (288 items)", {r: 288 for r in REPS}, pairs),
    ):
        for s in (*STAGES, "all_confirmed_failures"):
            if source is None:
                n = {r: by_rep[r] if s == "all_confirmed_failures" else count[r, s] for r in REPS}
            else:
                n = {
                    r: sum(
                        m[r].startswith("failure:")
                        and (s == "all_confirmed_failures" or m[r] == "failure:" + s)
                        for m in source
                    )
                    for r in REPS
                }
            contrast.append(
                {
                    "scope": scope,
                    "stage": s,
                    "JATS": n["JATS"],
                    "PDF_DOCLING": n["PDF_DOCLING"],
                    "denominator_each": den["JATS"],
                    "count_difference_JATS_minus_PDF": n["JATS"] - n["PDF_DOCLING"],
                    "pp_difference": round(100 * (n["JATS"] - n["PDF_DOCLING"]) / den["JATS"], 2),
                }
            )
    idx_items = {
        rep: {
            r["item_id"]
            for r in integrated
            if r["representation"] == rep and r["earliest_verified_failure_stage"] == "index"
        }
        for rep in REPS
    }
    index_overlap = [
        {"JATS_side": k, "PDF_DOCLING_state": v, "items": n}
        for (k, v), n in sorted(
            Counter(
                ("JATS index diagnosis", state(i, "PDF_DOCLING")) for i in idx_items["JATS"]
            ).items()
        )
    ]
    index_overlap += [
        {"JATS_side": v, "PDF_DOCLING_state": k, "items": n}
        for (k, v), n in sorted(
            Counter(
                ("PDF index diagnosis", state(i, "JATS")) for i in idx_items["PDF_DOCLING"]
            ).items()
        )
    ]

    # ---- 4.4 units
    unit_summary = []
    for rep in REPS:
        for label, keep in (
            ("all_cited", lambda u: True),
            (
                "cited_in_all_routes_lost_case",
                lambda u: u["strongest_case_scope"] == "all_routes_lost",
            ),
        ):
            u = [x for x in unit_rows if x["representation"] == rep and keep(x)]
            t = sorted(x["bge_tokens"] for x in u)
            med = (t[(len(t) - 1) // 2] + t[len(t) // 2]) / 2
            papers = Counter(x["paper_id"] for x in u)
            pc = Counter(
                r["paper_id"]
                for r in integrated
                if r["representation"] == rep
                and r["n_cited_excluded_units"]
                and (label == "all_cited" or r["F2_scope"] == "all_routes_lost")
            )
            unit_summary.append(
                {
                    "representation": rep,
                    "unit_set": label,
                    "distinct_units": len(u),
                    "case_references": sum(x["n_cases_citing"] for x in u),
                    "distinct_publications": len(papers),
                    "min_tokens": t[0],
                    "median_tokens": med,
                    "max_tokens": t[-1],
                    "over_by_at_most_16": sum(x <= 400 for x in t),
                    "over_by_at_most_64": sum(x <= 448 for x in t),
                    "over_by_at_most_128": sum(x <= 512 for x in t),
                    "more_than_twice_limit": sum(x > 768 for x in t),
                    "with_table_serialization": sum(x["table_serialization"] for x in u),
                    "with_tex_or_mathml_markup": sum(x["tex_or_mathml_markup"] for x in u),
                    "top3_publication_unit_share": prop(
                        sum(n for _, n in papers.most_common(3)), len(u)
                    ),
                    "top3_publication_case_share": prop(
                        sum(n for _, n in pc.most_common(3)), sum(pc.values())
                    ),
                }
            )
    kinds = []
    for rep in REPS:
        cen = [
            r
            for r in census
            if r["representation"] == rep and r["contributing_final_test"] == "True"
        ]
        for k in sorted({r["unit_kind"] for r in cen}):
            u = [x for x in unit_rows if x["representation"] == rep and x["unit_kind"] == k]
            n = sum(r["unit_kind"] == k for r in cen)
            kinds.append(
                {
                    "representation": rep,
                    "unit_kind": k,
                    "census_excluded_units_contributing_final_test": n,
                    "distinct_units_cited_as_relevant": len(u),
                    "share_of_census_excluded": prop(len(u), n),
                    "cases_citing_kind": len({c for x in u for c in x["case_ids"].split()}),
                }
            )
    pubs = [
        {
            "representation": rep,
            "paper_id": p,
            "confirmed_failures": sum(
                r["representation"] == rep and r["paper_id"] == p for r in integrated
            ),
            "index_diagnoses": sum(
                r["representation"] == rep
                and r["paper_id"] == p
                and r["earliest_verified_failure_stage"] == "index"
                for r in integrated
            ),
            "distinct_relevant_excluded_units": sum(
                x["representation"] == rep and x["paper_id"] == p for x in unit_rows
            ),
        }
        for rep in REPS
        for p in sorted({r["paper_id"] for r in integrated if r["representation"] == rep})
    ]
    case_over = []
    for rep in (*REPS, "ALL"):
        s = [
            r
            for r in integrated
            if rep in ("ALL", r["representation"]) and r["F2_scope"] == "all_routes_lost"
        ]
        case_over.append(
            {"representation": rep, "all_routes_lost_cases": len(s)}
            | {
                f"cases_smallest_cited_unit_at_most_{n}_over": sum(
                    r["smallest_cited_over_limit_by"] <= n for r in s
                )
                for n in (16, 64, 128)
            }
        )
    interact = [
        {
            k: r[k]
            for k in (
                "case_id",
                "representation",
                "earliest_verified_failure_stage",
                FLAGS[2],
                FLAGS[3],
                "cited_not_included_retrieved_chunks",
                "first_nonfitting_rank",
                "unused_budget_tokens",
                "context_stop_reason",
            )
        }
        for r in integrated
        if r[FLAGS[2]] != "no" or r[FLAGS[3]] != "no"
    ]

    # ---- 4.5 correctness
    correct = []
    for rep in (*REPS, "ALL"):
        groups = {
            f"confirmed_failure:{s}": [
                r
                for r in integrated
                if rep in ("ALL", r["representation"]) and r["earliest_verified_failure_stage"] == s
            ]
            for s in STAGES
        }
        groups["confirmed_failure:any"] = [
            r for r in integrated if rep in ("ALL", r["representation"])
        ]
        groups["stage_b_delivered"] = [
            r for r in table if rep in ("ALL", r["condition"]) and r["evidence_delivered"] == "yes"
        ]
        groups["stage_b_unresolved"] = [
            r
            for r in table
            if rep in ("ALL", r["condition"]) and r["evidence_delivered"] == "non_evaluable"
        ]
        for g, s in groups.items():
            c = Counter(r["answer_correct"] for r in s)
            correct.append(
                {
                    "representation": rep,
                    "group": g,
                    "observations": len(s),
                    "correct": c["yes"],
                    "incorrect": c["no"],
                    "correctness_unresolved": c["non_evaluable"],
                    "correct_over_evaluable": prop(c["yes"], c["yes"] + c["no"]),
                    "abstained": sum(r["completion_kind"] == "abstained" for r in s),
                    "unparseable": sum(r["completion_kind"] == "unparseable" for r in s),
                }
            )
    by_class = [
        {"representation": rep, "answer_class": cl, "stage": s, "cases": n}
        for (rep, cl, s), n in sorted(
            Counter(
                (r["representation"], r["answer_class"], r["earliest_verified_failure_stage"])
                for r in integrated
            ).items()
        )
    ]
    if not all(checks.values()):
        sys.exit(jtext(checks))

    T = P / "tables"
    write(P / "integrated/mechanism_integrated_73.csv", csv_text(integrated))
    for name, rows in (
        ("stage_by_representation", stage),
        ("eligible_305_partition", full305),
        ("flags_F1_F8", flags),
        ("flag_distinctions", distinct),
        ("flag_patterns", co),
        ("confidence_by_stage", conf),
        ("stage_by_answer_class", by_class),
        ("matched_item_states_305", matched),
        ("matched_cross_table", cross),
        ("paired_complete_case_stages", paired),
        ("stage_contrast", contrast),
        ("matched_index_diagnoses", index_overlap),
        ("correctness_by_stage", correct),
        ("assembly_retrieval_interactions", interact),
    ):
        write(T / f"{name}.csv", csv_text(rows))
    for name, rows in (
        ("excluded_unit_references", refs),
        ("excluded_units_deduplicated", unit_rows),
        ("excluded_unit_summary", unit_summary),
        ("excluded_unit_kinds_vs_census", kinds),
        ("publication_concentration", pubs),
        ("case_level_smallest_overage", case_over),
    ):
        write(P / "units" / f"{name}.csv", csv_text(rows))
    write(
        P / "validation/integration_receipt.json",
        jtext(
            {
                "all_pass": True,
                "keys_opened_after_validation": True,
                "checks": checks,
                "paired_rd_reproduced": rd_val,
                "unresolved_by_representation": dict(unresolved),
                "distinct_items_among_failures": len({r["item_id"] for r in integrated}),
            }
        ),
    )
    examples(a, P, integrated, unit_rows, matched, docs, cases, obs, rd)
    print(
        f"analysis: {len(checks)} integration checks pass; {len(refs)} unit references, {len(unit_rows)} distinct units"
    )


# ---------------------------------------------------------------------------- examples ----


def examples(a, P, integrated, units, matched, docs, cases, obs, rd) -> None:
    """Rule-selected examples (rules are printed with each), including counter-direction cases."""
    order = {r["case_id"]: i for i, r in enumerate(integrated)}
    by_case = {r["case_id"]: r for r in integrated}
    sbj = {}
    for f in sorted((rd / "evaluation/stage_b/stage_b_judgment").glob("drv_*.json")):
        j = json.loads(f.read_bytes())
        sbj[j["item_id"], j["representation"]] = j
    picks = []

    def pick(cat, rule, cid):
        picks.append((cat, rule, cid))

    for rep in REPS:
        other = REPS[1 - REPS.index(rep)]
        c = [
            r
            for r in integrated
            if r["representation"] == rep
            and r["earliest_verified_failure_stage"] == "index"
            and r["confidence"] == "high"
            and next(m for m in matched if m["item_id"] == r["item_id"])[other] == "delivered"
        ]
        if c:
            pick(
                "1 canonical evidence lost by whole-unit exclusion; same question delivered in the other representation",
                f"first {rep} high-confidence index case in review order whose {other} observation was delivered",
                c[0]["case_id"],
            )
    both = [
        m
        for m in matched
        if m["JATS"].startswith("failure") and m["PDF_DOCLING"].startswith("failure")
    ]
    if both:
        m = min(both, key=lambda m: min(order[m["JATS_case_id"]], order[m["PDF_DOCLING_case_id"]]))
        for rep in REPS:
            pick(
                "1b same question failing in both representations",
                "earliest-reviewed item with a confirmed failure in both",
                m[f"{rep}_case_id"],
            )
    for rep in REPS:
        c = sorted(
            (
                r
                for r in integrated
                if r["representation"] == rep and r["F2_scope"] == "all_routes_lost"
            ),
            key=lambda r: (r["smallest_cited_over_limit_by"], order[r["case_id"]]),
        )
        pick(
            "2 relevant unit only slightly over the 384-token limit",
            f"{rep} all-routes-lost case with the smallest overage",
            c[0]["case_id"],
        )
    for r in integrated:
        if r["earliest_verified_failure_stage"] == "assembly":
            pick(
                "3 sufficient indexed evidence omitted at context assembly",
                "all assembly-stage cases",
                r["case_id"],
            )
    c = [
        r
        for r in integrated
        if r["F5_incomplete_or_distributed_mse"] == "yes"
        and r["earliest_verified_failure_stage"] == "index"
    ]
    for rep in REPS:
        s = [r for r in c if r["representation"] == rep]
        if s:
            pick(
                "4 distributed or fragmented evidence",
                f"first {rep} index-stage case with F5=yes in review order",
                s[0]["case_id"],
            )
    for flag, label in (
        ("F6_unfaithful_evidence", "5 genuinely uncertain: detached table values (F6=yes)"),
    ):
        pick(
            label,
            "the only F6=yes case",
            next(r["case_id"] for r in integrated if r[flag] == "yes"),
        )
    c = [
        r
        for r in integrated
        if r["earliest_verified_failure_stage"] == "not_determined"
        and r["F6_unfaithful_evidence"] != "yes"
    ]
    for rep in REPS:
        s = [r for r in c if r["representation"] == rep]
        if s:
            pick(
                "5 genuinely uncertain mechanism",
                f"first other {rep} not_determined case in review order",
                s[0]["case_id"],
            )

    md = [
        "# Scientific example inventory (rule-selected; descriptive only)",
        "",
        "Selection rules are mechanical and stated with each example; examples were not chosen to favour the aggregate direction. Text quoted from retained artifacts; approved route summaries and notes are verbatim in the integrated CSV.",
        "",
    ]
    inv = []
    for cat, rule, cid in picks:
        r = by_case[cid]
        doc = docs[cases[cid]["document"]]
        m = next(m for m in matched if m["item_id"] == r["item_id"])
        other = REPS[1 - REPS.index(r["representation"])]
        j = sbj[r["item_id"], other]
        md += [
            f"## {cat}: {cid} ({r['representation']}, {r['paper_id']})",
            "",
            f"Rule: {rule}.",
            "",
            f"**Question:** {cases[cid]['question']}",
            "",
            f"Diagnosis: stage `{r['earliest_verified_failure_stage']}`, scope `{r['F2_scope']}`, confidence {r['confidence']}; original Stage A `{r['stage_a_label']}`, Stage C `{r['stage_c_status']}`; context {r['context_tokens']} Qwen tokens, first non-fitting rank {r['first_nonfitting_rank']}.",
            "",
            f"Approved route summary: {r['set_route_summary']}",
            "",
        ]
        for u in r["cited_excluded_units"].split():
            kind, tokens, text = doc["units"][u]
            md += [
                f"Excluded unit `{u}` ({kind}, {tokens} BGE tokens, {tokens - BGE_LIMIT} over), exact start:",
                "",
                "> " + re.sub(r"\s+", " ", text)[:600] + ("…" if len(text) > 600 else ""),
                "",
            ]
        md += [
            f"**Same question, {other}:** {m[other]}; correct: {m[other + '_correct']}; Stage B artifact `{obs[r['item_id'], other]['stage_b_artifact']}`."
        ]
        if m[other] == "delivered" and j.get("citations"):
            md += [""] + [
                f"- recorded Stage B citation (component {x['component_index'] + 1}): “{x['text']}”"
                for x in j["citations"]
            ]
        elif m[other].startswith("failure"):
            md += [
                f"Comparator case `{m[other + '_case_id']}`: {by_case[m[other + '_case_id']]['set_route_summary']}"
            ]
        md.append("")
        inv.append(
            {
                "category": cat,
                "selection_rule": rule,
                "case_id": cid,
                "representation": r["representation"],
                "paper_id": r["paper_id"],
                "item_id": r["item_id"],
                "stage": r["earliest_verified_failure_stage"],
                "other_representation_state": m[other],
            }
        )
    write(P / "examples/example_inventory.csv", csv_text(inv))
    write(P / "examples/EXAMPLES.md", "\n".join(md))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("step", choices=("validate", "analyze"))
    p.add_argument("--data", type=Path, default=L.EXTENSION_DATA)
    p.add_argument("--original", type=Path, default=L.ORIGINAL_DATA)
    a = p.parse_args(argv)
    {"validate": validate, "analyze": analyze}[a.step](a)


if __name__ == "__main__":
    main()
