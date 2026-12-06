"""Question-reformulation extension: selection, rewrites, retrieval, evaluation and summary.

A post-confirmatory exploratory study on top of the frozen campaign. Frozen artifacts are only
read; every output goes to a new file that must not already exist.

    python extensions/reformulation_study.py select-dev   --view DIR --out base.json
    python extensions/reformulation_study.py select-final --contexts F --items F --out base.json
    python extensions/reformulation_study.py check   --base base.json --candidates c.json --out packet.csv
    python extensions/reformulation_study.py freeze  --base base.json --packet packet.csv --per-question N --out m.json
    python extensions/reformulation_study.py contexts --manifest m.json --collection DIR --collection-contexts F \
        --tokenizer-root DIR --out contexts.json
    python extensions/reformulation_study.py evaluate --contexts contexts.json --results DIR --items F --out rows.csv
    python extensions/reformulation_study.py analyze  --rows rows.csv --decisions d.csv --out summary.json
"""

import argparse
import csv
import io
import json
import math
import random
import re
import time
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from biorag_repro.benchmark.development_view import (
    BENCHMARK_V1_DEVELOPMENT_SHA256,
    read_development_view,
)
from biorag_repro.benchmark.models import BenchmarkItem
from biorag_repro.benchmark.storage import decode_jsonl
from biorag_repro.core.hashing import (
    canonical_json_bytes,
    read_verified_bytes,
    sha256_bytes,
    sha256_file,
)
from biorag_repro.core.manifest import ArtifactRef
from biorag_repro.core.storage import read_project_json
from biorag_repro.evaluation.answer_scoring import normalized_answer, score_answer
from biorag_repro.evaluation.stage_a import item_digest
from biorag_repro.evaluation.stage_c_models import ADJUDICABLE
from biorag_repro.generation.parsing import parse_output
from biorag_repro.retrieval import bm25, context
from biorag_repro.retrieval.chunking import verified_once
from biorag_repro.retrieval.models import (
    Bm25Index,
    Chunk,
    ChunkSet,
    ContextRecord,
    RankedRetrieval,
)
from biorag_repro.retrieval.storage import record_ref
from biorag_repro.retrieval.validation import load_configuration

SEED = 20261201
REPRESENTATIONS = ("JATS", "PDF_DOCLING")
ALLOCATION = {  # rarest first, so scarce classes claim their publications first
    "dataset_cohort": 1,
    "bounded_entity_set": 1,
    "biological_entity": 2,
    "categorical_conclusion": 6,
    "quantitative_value": 14,
}
SCORING_RULES = "v2"
BENCHMARK_ITEMS_SHA256 = "4fef16798f2c6765b89b0e56ded1686b30ac0bbbce1f748230a87c6a247350a1"


def write_new(path: Path, data: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8", newline="") as handle:
        handle.write(data)
    print(f"{path} sha256={sha256_file(path)}")


def dump(value) -> str:
    return json.dumps(value, ensure_ascii=False, indent=1, sort_keys=True) + "\n"


# ---- base questions ----------------------------------------------------------------------


def select(items: list[dict], allocation: dict[str, int], seed: int = SEED) -> list[dict]:
    """Outcome-independent: only item id, paper id and answer class decide. One per paper."""
    used: set[str] = set()
    chosen = []
    for answer_class, wanted in allocation.items():
        ranked = sorted(
            (i for i in items if i["answer_class"] == answer_class),
            key=lambda i: sha256_bytes(f"{seed}:{i['item_id']}".encode()),
        )
        got = 0
        for item in ranked:
            if got == wanted:
                break
            if item["paper_id"] not in used:
                used.add(item["paper_id"])
                chosen.append(item)
                got += 1
        if got != wanted:
            raise SystemExit(f"allocation infeasible: {answer_class} {got}/{wanted}")
    return sorted(chosen, key=lambda i: i["item_id"])


def base_record(item: dict) -> dict:
    return {k: item[k] for k in ("item_id", "paper_id", "answer_class", "question")}


def select_dev(args) -> None:
    _, items = read_development_view(args.view, BENCHMARK_V1_DEVELOPMENT_SHA256)
    rows = [{**i.model_dump(mode="json"), "item_sha256": item_digest(i)} for i in items]
    chosen = select(rows, dict.fromkeys(ALLOCATION, 1))
    base = [{**base_record(i), "item_sha256": i["item_sha256"]} for i in chosen]
    write_new(args.out, dump({"scope": "development", "seed": SEED, "base": base}))


def select_final(args) -> None:
    """Selects from the retained generator inputs only: no gold, evidence or outcomes."""
    records = json.loads(args.contexts.read_bytes())["records"]
    items = {r["item_id"]: base_record(r) for r in records if r["split"] == "final_test"}
    chosen = select(list(items.values()), ALLOCATION)
    # Gold is not consulted: the frozen release only supplies each chosen item's hash.
    data = read_verified_bytes(args.items, BENCHMARK_ITEMS_SHA256)
    digests = {i.item_id: item_digest(i) for i in decode_jsonl(data, BenchmarkItem)}
    chosen = [{**c, "item_sha256": digests[c["item_id"]]} for c in chosen]
    write_new(
        args.out,
        dump(
            {
                "scope": "final_test",
                "status": "proposed_pending_researcher_approval",
                "seed": SEED,
                "source_contexts_sha256": sha256_file(args.contexts),
                "base": chosen,
            }
        ),
    )


# ---- rewrite candidates ------------------------------------------------------------------

NUMBER = re.compile(r"\d+(?:[.,]\d+)*%?")
NUMBER_WORDS = [
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "first",
    "second",
    "third",
]
QUALIFIERS = {
    "not",
    "no",
    "only",
    "all",
    "least",
    "most",
    "more",
    "less",
    "than",
    "before",
    "after",
    "between",
    "during",
    "total",
    "mean",
    "median",
    "average",
    "primary",
    "secondary",
    "initial",
    "final",
    "each",
    "both",
    "either",
    "neither",
    "except",
    "excluding",
    "including",
    "highest",
    "lowest",
    "maximum",
    "minimum",
    "approximately",
    "increased",
    "decreased",
    "higher",
    "lower",
}


def words(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold())


def terms(text: str) -> set[str]:
    """Acronyms, gene-like and numbered identifiers that a rewrite should keep verbatim."""
    found = re.findall(r"\b[\w-]+\b", text)
    return {t for t in found if any(c.isupper() for c in t[1:]) or any(c.isdigit() for c in t)}


def screen(original: str, candidate: str, earlier: list[str], answers: list[str]) -> list[str]:
    """Automatic flags only. Equivalence is decided by the researcher, never here."""
    flags = []
    o, c = words(original), words(candidate)
    if c == o:
        flags.append("unchanged")
    elif len(set(o) & set(c)) / len(set(o) | set(c)) >= 0.85:
        flags.append("near_trivial")
    if any(words(e) == c for e in earlier):
        flags.append("duplicate")

    def numbers(text, tokens):
        return Counter(NUMBER.findall(text)) + Counter(t for t in tokens if t in NUMBER_WORDS)

    if numbers(original, o) != numbers(candidate, c):
        flags.append("numbers_changed")
    changed = sorted((QUALIFIERS & set(o)) ^ (QUALIFIERS & set(c)))
    if changed:
        flags.append("qualifiers_changed:" + "|".join(changed))
    lost = sorted(t for t in terms(original) if t.casefold() not in candidate.casefold())
    if lost:
        flags.append("terms_missing:" + "|".join(lost))
    folded, source = f" {' '.join(c)} ", f" {' '.join(o)} "
    for answer in answers:
        needle = f" {' '.join(words(answer))} "
        if needle.strip() and needle in folded and needle not in source:
            flags.append("possible_answer_leakage")
            break
    if not candidate.strip().endswith("?"):
        flags.append("not_a_question")
    return flags


def gold_strings(gold: dict) -> list[str]:
    """Every string of the gold answer; used for leakage screening, never for generation."""
    if isinstance(gold, dict):
        return [s for k, v in gold.items() if k != "answer_class" for s in gold_strings(v)]
    if isinstance(gold, list):
        return [s for v in gold for s in gold_strings(v)]
    return [gold] if isinstance(gold, str) and len(gold) > 1 and gold != "eq" else []


def check(args) -> None:
    base = json.loads(args.base.read_bytes())["base"]
    candidates = json.loads(args.candidates.read_bytes())
    golds = {}
    if args.items:
        for line in args.items.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            golds[row["item_id"]] = gold_strings(row["gold"])
    if set(candidates["candidates"]) != {b["item_id"] for b in base}:
        raise SystemExit("candidates and base questions name different items")
    import io

    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(
        ["item_id", "n", "original", "candidate", "flags", "decision", "reason", "generator"]
    )
    for b in base:
        earlier: list[str] = []
        for n, text in enumerate(candidates["candidates"][b["item_id"]], 1):
            flags = screen(b["question"], text, earlier, golds.get(b["item_id"], []))
            if not args.items:
                flags.append("leakage_not_checked")
            earlier.append(text)
            writer.writerow(
                [
                    b["item_id"],
                    n,
                    b["question"],
                    text,
                    ";".join(flags),
                    "",
                    "",
                    candidates["generator"],
                ]
            )
    write_new(args.out, out.getvalue())


LEDGER_COLUMNS = [
    "item_id",
    "n",
    "round",
    "review_order",
    "original",
    "candidate",
    "flags",
    "status",
    "prompt",
]


def gold_reference(item: dict) -> str:
    gold = {k: v for k, v in item["gold"].items() if v not in (None, "")}
    return json.dumps(gold, ensure_ascii=False)


def mse_reference(item: dict) -> str:
    return " || ".join(
        "; ".join(f"{c['role']}={c['text']}" for c in s["components"])
        for s in item["evidence_sets"]
    )


def import_candidates(args) -> None:
    """Merge candidate files in round order, screen, and write the ledger and acceptance packet.

    Nothing is dropped: exact duplicates and unchanged text are kept in the ledger as
    `auto_excluded`. Packet order is deterministic: unflagged first, then flagged, each by n.
    """
    base = json.loads(args.base.read_bytes())["base"]
    questions = {b["item_id"]: b["question"] for b in base}
    files = sorted(
        (json.loads(p.read_bytes()) for p in args.candidates), key=lambda f: f["rounds"][0]
    )
    golds, references = {}, {}
    if args.items:
        frozen = {b["item_id"]: b.get("item_sha256") for b in base}
        for line in args.items.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            golds[row["item_id"]] = gold_strings(row["gold"])
            if row["item_id"] in questions:
                digest = item_digest(BenchmarkItem.model_validate(row))
                if frozen[row["item_id"]] and digest != frozen[row["item_id"]]:
                    raise SystemExit(f"{row['item_id']}: item differs from the frozen base hash")
                references[row["item_id"]] = (gold_reference(row), mse_reference(row))
        if set(references) != set(questions):
            raise SystemExit("the items file lacks some base questions")
    identity = {k: files[0][k] for k in ("model", "model_manifest_sha256", "sampling")}
    prompts = {f["prompt_sha256"][:12] for f in files}
    per_item: dict[str, list[tuple[int, str, str]]] = {i: [] for i in questions}
    seen_rounds: dict[str, set] = {i: set() for i in questions}
    for f in files:
        if {k: f[k] for k in identity} != identity:
            raise SystemExit("candidate files come from different generator settings")
        for item_id, text in f["questions"].items():
            if questions.get(item_id) != text:
                raise SystemExit(f"{item_id}: question differs from the base file")
        for item_id in f["candidates"]:
            offset = 0
            for call in (c for c in f["calls"] if c["item_id"] == item_id):
                if call["round"] in seen_rounds[item_id]:
                    raise SystemExit(f"{item_id}: round {call['round']} appears twice")
                seen_rounds[item_id].add(call["round"])
                texts = f["candidates"][item_id][offset : offset + call["parsed"]]
                offset += call["parsed"]
                per_item[item_id] += [(call["round"], t, f["prompt_sha256"][:12]) for t in texts]
    carried: dict[tuple[str, str], tuple[str, str]] = {}
    if args.decisions:
        with open(args.decisions, encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                if row["decision"].strip():
                    carried[(row["item_id"], row["candidate"])] = (row["decision"], row["reason"])
    ledger, summary = [], {}
    for item_id, original in questions.items():
        earlier: list[str] = []
        rows = []
        for n, (round_no, text, prompt) in enumerate(per_item[item_id], 1):
            flags = screen(original, text, earlier, golds.get(item_id, []))
            if not args.items:
                flags.append("leakage_not_checked")
            earlier.append(text)
            excluded = bool({"unchanged", "duplicate"} & set(flags))
            rows.append(
                {
                    "item_id": item_id,
                    "n": n,
                    "round": round_no,
                    "prompt": prompt,
                    "original": original,
                    "candidate": text,
                    "flags": ";".join(flags),
                    "status": "auto_excluded" if excluded else "for_review",
                }
            )
        review = [r for r in rows if r["status"] == "for_review"]
        ordered = []  # per prompt, in the order the prompts first appear: unflagged, then flagged
        for prompt in dict.fromkeys(r["prompt"] for r in review):
            block = [r for r in review if r["prompt"] == prompt]
            clean = [
                r for r in block if not r["flags"].replace("leakage_not_checked", "").strip(";")
            ]
            ordered += clean + [r for r in block if r not in clean]
        for order, r in enumerate(ordered, 1):
            r["review_order"] = order
        ledger += rows
        openers = {words(r["candidate"])[0] for r in review if words(r["candidate"])}
        summary[item_id] = {
            "candidates": len(rows),
            "auto_excluded": len(rows) - len(review),
            "for_review": len(review),
            "unflagged": sum(
                1 for r in ordered if not r["flags"].replace("leakage_not_checked", "").strip(";")
            ),
            "distinct_openers": len(openers),
            "rounds": sorted(seen_rounds[item_id]),
        }
    args.out_dir.mkdir(parents=True, exist_ok=True)

    def table(columns, data):
        out = io.StringIO()
        writer = csv.DictWriter(out, columns, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(data)
        return out.getvalue()

    for r in ledger:
        r.setdefault("review_order", "")
    write_new(args.out_dir / "candidate_ledger.csv", table(LEDGER_COLUMNS, ledger))
    packet = []
    for item_id in questions:
        mine = sorted(
            (r for r in ledger if r["item_id"] == item_id and r["review_order"]),
            key=lambda r: r["review_order"],
        )
        for r in mine:
            decision, reason = carried.get((item_id, r["candidate"]), ("", ""))
            packet.append(
                {
                    **r,
                    "decision": decision,
                    "reason": reason,
                    "generator": f"{identity['model']} sampled",
                    "gold_reference": references.get(item_id, ("", ""))[0],
                    "mse_reference": references.get(item_id, ("", ""))[1],
                }
            )
    placed = {(r["item_id"], r["candidate"]) for r in packet}
    dropped = sorted(set(carried) - placed)
    if dropped:  # an approved decision must never vanish silently
        raise SystemExit(f"{len(dropped)} carried decisions match no packet row, e.g. {dropped[0]}")
    write_new(
        args.out_dir / "acceptance_packet.csv",
        table(
            [
                "item_id",
                "n",
                "round",
                "prompt",
                "review_order",
                "original",
                "candidate",
                "flags",
                "decision",
                "reason",
                "generator",
                "gold_reference",
                "mse_reference",
            ],
            packet,
        ),
    )
    write_new(
        args.out_dir / "candidate_summary.json",
        dump(
            {
                "generator": identity,
                "prompts": sorted(prompts),
                "items_sha256": sha256_file(args.items) if args.items else None,
                "items": summary,
            }
        ),
    )
    short = {i: v["for_review"] for i, v in summary.items() if v["for_review"] < 30}
    print(
        json.dumps(
            {
                "items": len(summary),
                "candidates": len(ledger),
                "for_review": sum(v["for_review"] for v in summary.values()),
                "fewer_than_30_for_review": short,
            },
            indent=1,
        )
    )


SUPP_ROUNDS = ((1, 3, 2), (4, 9, 3), (10, 13, 4), (20, 20, 6))


def supplement_rounds(missing: int) -> int:
    for low, high, rounds in SUPP_ROUNDS:
        if low <= missing <= high:
            return rounds
    raise SystemExit(f"no round allocation for {missing} missing")


def supplement_base(args) -> None:
    """Per-allocation generator inputs: question text and that question's earlier wordings only."""
    base = json.loads(args.base.read_bytes())["base"]
    with open(args.packet, encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    with open(args.ledger, encoding="utf-8-sig", newline="") as handle:
        ledger = list(csv.DictReader(handle))
    instructions = json.loads(args.instructions.read_bytes()) if args.instructions else {}
    rounds_for = json.loads(args.rounds.read_bytes()) if args.rounds else {}
    if instructions and not set(instructions) <= {b["item_id"] for b in base}:
        raise SystemExit("instructions name an unknown item")
    jobs: dict[int, list[dict]] = defaultdict(list)
    plan = {}
    for b in base:
        accepted = sum(
            r["decision"].strip().lower() == "accept" for r in rows if r["item_id"] == b["item_id"]
        )
        missing = args.per_question - accepted
        if missing <= 0:
            continue
        seen = {}
        for r in ledger:
            if r["item_id"] == b["item_id"]:
                seen.setdefault(" ".join(words(r["candidate"])), r["candidate"])
        record = {
            "item_id": b["item_id"],
            "question": b["question"],
            "exclude": list(seen.values()),
        }
        if args.prompt_id == "supp2":
            if not instructions.get(b["item_id"]):
                raise SystemExit(f"{b['item_id']}: supp2 needs a question-specific instruction")
            record["instruction"] = instructions[b["item_id"]]
        rounds = rounds_for.get(b["item_id"]) or supplement_rounds(missing)
        jobs[rounds].append(record)
        plan[b["item_id"]] = {"accepted": accepted, "missing": missing, "rounds": rounds}
    first = max(int(r["round"]) for r in ledger) + 1
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for rounds, records in sorted(jobs.items()):
        write_new(
            args.out_dir / f"base_s{rounds}.json",
            dump({"scope": "supplementary", "prompt_id": args.prompt_id, "base": records}),
        )
    write_new(
        args.out_dir / "supplement_plan.json",
        dump(
            {
                "source_ledger_sha256": sha256_file(args.ledger),
                "source_packet_sha256": sha256_file(args.packet),
                "first_round": first,
                "total_missing": sum(v["missing"] for v in plan.values()),
                "questions": plan,
            }
        ),
    )
    print(
        json.dumps(
            {f"s{k}": len(v) for k, v in sorted(jobs.items())}
            | {"first_round": first, "missing": sum(v["missing"] for v in plan.values())}
        )
    )


def shortfall(args) -> None:
    """Questions below the target after review, and the command that adds candidates for them."""
    base = json.loads(args.base.read_bytes())["base"]
    with open(args.packet, encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    with open(args.ledger, encoding="utf-8-sig", newline="") as handle:
        ledger = list(csv.DictReader(handle))
    report = {}
    for b in base:
        mine = [r for r in rows if r["item_id"] == b["item_id"]]
        accepted = sum(r["decision"].strip().lower() == "accept" for r in mine)
        decided = sum(bool(r["decision"].strip()) for r in mine)
        undecided = len(mine) - decided
        last = max(int(r["round"]) for r in ledger if r["item_id"] == b["item_id"])
        need = max(
            0, args.per_question - accepted - undecided * (accepted / decided if decided else 0.5)
        )
        if accepted < args.per_question:
            report[b["item_id"]] = {
                "accepted": accepted,
                "undecided": undecided,
                "expected_still_missing": round(need, 1),
                "last_round": last,
            }
    ids = ",".join(report)
    rounds = max(
        (math.ceil(v["expected_still_missing"] / 4) + 1 for v in report.values()), default=0
    )
    first = max((v["last_round"] for v in report.values()), default=0) + 1
    print(json.dumps(report, indent=1))
    if report:
        print(
            f"\nAdd candidates: generate_answers.py rewrite --job extra:BASE_FILE:{rounds} "
            f"--first-round {first} --only {ids} ..."
        )
        print(
            "then: reformulation_study.py import-candidates --candidates <all candidate files> "
            "--decisions <decided packet> ..."
        )


def extension_id(base: dict, variant: str, question: str) -> str:
    key = [base["item_id"], base.get("item_sha256"), variant, question]
    return "x_" + sha256_bytes(canonical_json_bytes(key))[:32]


def wordings(base: list[dict], accepted: dict[str, list[str]]) -> list[dict]:
    out = []
    for b in base:
        pairs = [("original", b["question"])] + [("rewrite", t) for t in accepted[b["item_id"]]]
        for variant, question in pairs:
            out.append(
                {
                    **{k: b[k] for k in ("item_id", "paper_id", "answer_class")},
                    "item_sha256": b.get("item_sha256"),
                    "variant": variant,
                    "question": question,
                    "ext_id": extension_id(b, variant, question),
                }
            )
    if len({w["ext_id"] for w in out}) != len(out):
        raise SystemExit("two wordings of one base question are identical")
    return out


def freeze(args) -> None:
    """Write the manifest. `--smoke` takes undecided candidates for engineering tests only."""
    base = json.loads(args.base.read_bytes())
    with open(args.packet, encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    accepted: dict[str, list[str]] = defaultdict(list)
    rejected, unused = [], []
    for row in rows:
        decision = row["decision"].strip().lower()
        if args.smoke:
            decision = "accept" if "unchanged" not in row["flags"] else "reject"
        if decision in ("", "unused") and len(accepted[row["item_id"]]) >= args.per_question:
            unused.append(row)  # kept: not reviewed because the target was already reached
            continue
        if decision not in ("accept", "reject"):
            raise SystemExit(f"{row['item_id']} #{row['n']} has no accept/reject decision")
        if decision == "reject":
            if not args.smoke and not row["reason"].strip():
                raise SystemExit(f"{row['item_id']} #{row['n']}: a rejection needs a reason")
            rejected.append(row)
        elif len(accepted[row["item_id"]]) < args.per_question:
            accepted[row["item_id"]].append(row["candidate"])
    short = {
        b["item_id"]: len(accepted[b["item_id"]])
        for b in base["base"]
        if len(accepted[b["item_id"]]) != args.per_question
    }
    if short:
        raise SystemExit(f"too few accepted rewrites: {short}")
    write_new(
        args.out,
        dump(
            {
                "scope": base["scope"],
                "status": "engineering_smoke_only" if args.smoke else "researcher_accepted",
                "per_question": args.per_question,
                "base_sha256": sha256_file(args.base),
                "packet_sha256": sha256_file(args.packet),
                "rejected": rejected,
                "unused": unused,
                "wordings": wordings(base["base"], accepted),
            }
        ),
    )


# ---- retrieval and context ---------------------------------------------------------------


class Collection:
    """One representation of a published retrieval collection, read by recorded hash."""

    def __init__(self, root: Path, package: dict, representation: str):
        (entry,) = (
            i
            for i in package["header"]["indexes"]
            if (i["arm"], i["representation"]) == ("confirmatory", representation)
        )
        self.root = root
        self.index_ref = ArtifactRef(**entry["index"])
        self.index_manifest = ArtifactRef(**entry["manifest"])
        self.index = self._read(self.index_ref, Bm25Index)
        found: dict[str, Chunk] = {}
        for ref in self.index.chunk_sets:
            chunk_set = self._read(ref, ChunkSet)
            data = read_verified_bytes(root / chunk_set.chunks.logical_ref, chunk_set.chunks.sha256)
            found.update((record_ref(c).artifact_id, c) for c in decode_jsonl(data, Chunk))
        self.by_id = found
        self.chunks = [found[i] for i in self.index.ordered_chunk_ids]
        for chunk, row in zip(self.chunks, self.index.tokenized_corpus, strict=True):
            if bm25.tokenize(chunk.rendered_text) != row:
                raise SystemExit("index tokens differ from the chunk text")
        # Reuse the exact configuration references of the frozen confirmatory records.
        record = next(
            r
            for r in package["records"]
            if (r["matrix_arm"], r["condition"]) == ("confirmatory", representation)
        )
        ref = ArtifactRef(**record["context_record"])
        frozen = self._read(ref, ContextRecord)
        self.template = frozen
        self.ranked_configuration = self._read(frozen.retrieval, RankedRetrieval).configuration
        self.settings = load_configuration(self.ranked_configuration, root)
        self.index_settings = load_configuration(self.index.configuration, root)

    def _read(self, ref: ArtifactRef, kind):
        return read_project_json(self.root / ref.logical_ref, ref.sha256, kind)

    def run(self, query_id: str, question: str, paper_id: str, count):
        """Frozen ranking (full-representation statistics, one paper) and frozen packing."""
        query = bm25.Query(
            query_id=query_id,
            question=question,
            scope="designated_paper",
            designated_paper_id=paper_id,
        )
        ranked = bm25._rank(
            self.index,
            self.chunks,
            query,
            self.ranked_configuration,
            self.settings,
            self.index_settings,
            self.index_ref,
            self.index_manifest,
        )
        candidates = [self.by_id[h.chunk.artifact_id] for h in ranked.hits]
        decisions, text, tokens, stop = context.pack(candidates, count)
        record = ContextRecord(
            **{
                **self.template.model_dump(),
                "retrieval": record_ref(ranked),
                "retrieval_build_manifest": bm25.manifest_ref(ranked, self.index_manifest),
                "decisions": decisions,
                "included_chunk_ids": [d.chunk_id for d in decisions if d.decision == "included"],
                "exact_context": text,
                "generator_tokens": tokens,
                "stop_reason": stop,
            }
        )
        return ranked, record


def contexts(args) -> None:
    manifest = json.loads(args.manifest.read_bytes())
    package = json.loads(args.collection_contexts.read_bytes())
    count = context.QwenCounter(args.tokenizer_root, context.tokenizer_snapshot())
    frozen = {
        (r["item_id"], r["condition"]): r
        for r in package["records"]
        if r["matrix_arm"] == "confirmatory"
    }
    records, timing, checked = [], {}, 0
    for representation in REPRESENTATIONS:
        start = time.perf_counter()
        with verified_once():
            collection = Collection(args.collection, package, representation)
            loaded = time.perf_counter()
            for w in manifest["wordings"]:
                ranked, record = collection.run(w["ext_id"], w["question"], w["paper_id"], count)
                if any(h.paper_id != w["paper_id"] for h in ranked.hits):
                    raise SystemExit("retrieval left the source publication")
                if w["variant"] == "original":
                    reference = frozen[w["item_id"], representation]
                    if (
                        reference["question"] != w["question"]
                        or reference["context"] != record.exact_context
                    ):
                        raise SystemExit(
                            f"{w['item_id']} {representation}: original wording does not "
                            "reproduce the frozen context"
                        )
                    checked += 1
                records.append(
                    {
                        **w,
                        "condition": representation,
                        "context": record.exact_context,
                        "context_sha256": sha256_bytes(record.exact_context.encode()),
                        "context_tokens": record.generator_tokens,
                        "stop_reason": record.stop_reason,
                        "candidate_chunk_ids": [h.chunk.artifact_id for h in ranked.hits],
                        "included_chunk_ids": record.included_chunk_ids,
                        "retrieval_config_sha256": ranked.configuration.resolved_sha256,
                        "ranked_retrieval": ranked.model_dump(mode="json"),
                        "context_record": record.model_dump(mode="json"),
                    }
                )
        timing[representation] = {
            "load_seconds": round(loaded - start, 2),
            "query_seconds": round(time.perf_counter() - loaded, 2),
        }
        print(representation, timing[representation])
    print(f"original-wording contexts identical to the frozen collection: {checked}")
    write_new(
        args.out,
        dump(
            {
                "manifest_sha256": sha256_file(args.manifest),
                "manifest_status": manifest["status"],
                "scope": manifest["scope"],
                "collection_contexts_sha256": sha256_file(args.collection_contexts),
                "originals_verified": checked,
                "timing": timing,
                "records": records,
            }
        ),
    )


# ---- evaluation preparation --------------------------------------------------------------


def evidence_key(item_id: str, representation: str, included: list[str], text_sha256: str) -> str:
    """Same item, representation, included chunks and text: the only valid Stage B reuse."""
    key = [item_id, representation, included, text_sha256]
    return "b_" + sha256_bytes(canonical_json_bytes(key))[:24]


def published_stage_b(records: Path, root: Path) -> tuple[dict[str, str], dict]:
    """Published judgments: exact-context reuse, and chunk evidence for unapplied suggestions.

    Returns {evidence key: status} (conflicting duplicates dropped) and
    {(item, representation): [(status, cited chunks, included chunks)]}.
    """
    seen: dict[str, set[str]] = defaultdict(set)
    judged: dict[tuple[str, str], list] = defaultdict(list)
    for path in sorted(records.rglob("stage_b_judgment/*.json")):
        if path.name.endswith(".build.json"):
            continue
        judgment = json.loads(path.read_bytes())
        ref = judgment["context"]
        value = read_project_json(root / ref["logical_ref"], ref["sha256"], ContextRecord)
        key = evidence_key(
            judgment["item_id"],
            value.representation,
            value.included_chunk_ids,
            sha256_bytes(value.exact_context.encode()),
        )
        seen[key].add(judgment["status"])
        judged[judgment["item_id"], value.representation].append(
            (
                judgment["status"],
                {c["chunk_id"] for c in judgment.get("citations") or []},
                set(value.included_chunk_ids),
            )
        )
    return {k: v.pop() for k, v in seen.items() if len(v) == 1}, judged


def suggest(included: set[str], judged: list) -> str:
    """A review aid, never a judgment: whether it may be applied needs researcher approval."""
    found = set()
    for status, cited, chunks in judged:
        if status == "delivered" and cited and cited <= included:
            found.add("delivered_cited_chunks_present")
        if status == "not_delivered" and included <= chunks:
            found.add("not_delivered_subset_of_judged")
    return found.pop() if len(found) == 1 else ""


def adjudication_group(item: BenchmarkItem, reason: str, interpreted, answer) -> str:
    """The frozen decision key (item, rules, reason, interpreted reading, normalized answer)."""
    key = [
        item.item_id,
        item_digest(item),
        SCORING_RULES,
        reason or "",
        *interpreted,
        json.dumps(normalized_answer(answer, item.answer_class), ensure_ascii=False),
    ]
    return "c_" + sha256_bytes(canonical_json_bytes(key))[:24]


def evaluate_one(item: BenchmarkItem, result: dict | None) -> tuple[str, str, str]:
    """(stage_c_status, reason, adjudication group), with the frozen zero and missing rules.

    A group exists exactly where the frozen campaign queued a case: a deterministic
    non-evaluable score with an adjudicable reason (never `gold_unusable`)."""
    if result is None or result["status"] != "completed":
        return "missing", "operational_failure" if result else "not_run", ""
    if result["parse_status"] == "unparseable":
        return "incorrect", "unparseable", ""
    if result["abstained"]:
        return "incorrect", "abstained", ""
    verdict = score_answer(item.gold, result["answer"], SCORING_RULES)
    group = ""
    if verdict.status == "non_evaluable" and verdict.reason in ADJUDICABLE:
        group = adjudication_group(item, verdict.reason, verdict.interpreted, result["answer"])
    return verdict.status, verdict.reason or "", group


def published_adjudications(root: Path) -> dict[str, dict]:
    """Earlier reviewer decisions by group; valid only for the same item, rules, reading, answer.

    Conflicting decisions for one group are dropped, never chosen between."""
    stage_c = root / "evaluation" / "stage_c" / "stage_c_score"
    scores = {p.name: json.loads(p.read_bytes()) for p in stage_c.glob("*.json")}
    found: dict[str, list[dict]] = defaultdict(list)
    for value in scores.values():
        if value["basis"] != "reviewer" or value["scoring_rules"] != SCORING_RULES:
            continue
        auto = scores[Path(value["automatic"]["logical_ref"]).name]
        raw = (root / value["output"]["logical_ref"]).read_text(encoding="utf-8")
        parsed = parse_output(raw, "short_answer_json_v1")
        key = [
            value["item_id"],
            value["item_sha256"],
            value["scoring_rules"],
            auto["reason"] or "",
            *value["interpreted"],
            json.dumps(normalized_answer(parsed.answer, value["answer_class"]), ensure_ascii=False),
        ]
        found["c_" + sha256_bytes(canonical_json_bytes(key))[:24]].append(value)
    out = {}
    for group, values in found.items():
        if len({v["status"] for v in values}) == 1:
            v = values[0]
            out[group] = {k: v[k] for k in ("status", "reviewer", "at_utc", "rationale")}
    return out


def stage_b_subset(records: list[dict], per_question: int | None) -> set[str]:
    """ext_ids whose evidence is judged: all originals, and per question the first N rewrites in a
    fixed hash order of the wording identity (nested for 10 < 20 < 30). Outcome-independent."""
    if per_question is None:
        return {r["ext_id"] for r in records}
    rewrites: dict[str, set[str]] = defaultdict(set)
    for r in records:
        if r["variant"] == "rewrite":
            rewrites[r["item_id"]].add(r["ext_id"])
    chosen = {r["ext_id"] for r in records if r["variant"] == "original"}
    for ids in rewrites.values():
        chosen |= set(
            sorted(ids, key=lambda e: sha256_bytes(f"{SEED}:{e}".encode()))[:per_question]
        )
    return chosen


def evaluate(args) -> None:
    package = json.loads(args.contexts.read_bytes())
    lines = args.items.read_text(encoding="utf-8").splitlines()
    items = {i.item_id: i for i in (BenchmarkItem.model_validate_json(x) for x in lines)}
    results = {}
    for path in args.results.glob("*.json"):
        value = json.loads(path.read_bytes())
        results[value["ext_id"], value["condition"]] = value
    reuse, judged = (
        published_stage_b(args.stage_b, args.published_root) if args.stage_b else ({}, {})
    )
    in_subset = stage_b_subset(package["records"], args.stage_b_per_question)
    prior = published_adjudications(args.adjudications) if args.adjudications else {}
    rows = []
    for r in package["records"]:
        item = items[r["item_id"]]
        if item_digest(item) != r["item_sha256"]:
            raise SystemExit(f"{item.item_id}: benchmark item differs from the manifest")
        result = results.get((r["ext_id"], r["condition"]))
        if result and result["context_sha256"] != r["context_sha256"]:
            raise SystemExit(f"{r['ext_id']}: result was generated from another context")
        status, reason, group = evaluate_one(item, result)
        basis = "deterministic" if status in ("correct", "incorrect") else ""
        if group in prior:  # same item, reading and answer, decided earlier by the researcher
            status = prior[group]["status"]
            reason = "" if status == "correct" else "adjudicated_incorrect"
            basis = "reused_adjudication"
        key = evidence_key(
            r["item_id"], r["condition"], r["included_chunk_ids"], r["context_sha256"]
        )
        rows.append(
            {
                **{k: r[k] for k in ("ext_id", "item_id", "paper_id", "answer_class")},
                "variant": r["variant"],
                "condition": r["condition"],
                "stage_b_group": key,
                "stage_b_status": reuse.get(
                    key, "pending_review" if r["ext_id"] in in_subset else "not_in_subset"
                ),
                "stage_b_basis": "reused_exact_context" if key in reuse else "",
                "stage_b_suggestion": ""
                if key in reuse or r["ext_id"] not in in_subset
                else suggest(
                    set(r["included_chunk_ids"]), judged.get((r["item_id"], r["condition"]), [])
                ),
                "stage_c_group": group,
                "stage_c_status": status,
                "stage_c_basis": basis,
                "stage_c_reason": reason,
                "answer": json.dumps(result and result.get("answer"), ensure_ascii=False),
                "included_chunk_ids": " ".join(r["included_chunk_ids"]),
                "candidate_chunk_ids": " ".join(r["candidate_chunk_ids"]),
            }
        )
    import io

    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    write_new(args.out, out.getvalue())
    print(
        "stage_b contexts to review:",
        len({r["stage_b_group"] for r in rows if r["stage_b_status"] == "pending_review"}),
        "| stage_b rows reused:",
        sum(r["stage_b_basis"] != "" for r in rows),
        "| suggestions (not applied):",
        sum(r["stage_b_suggestion"] != "" for r in rows),
        "| stage_c:",
        dict(Counter(r["stage_c_status"] for r in rows)),
        "| stage_c groups to adjudicate:",
        len(
            {
                r["stage_c_group"]
                for r in rows
                if r["stage_c_group"] and r.get("stage_c_basis") == ""
            }
        ),
        "| stage_c reused adjudications:",
        sum(r["stage_c_basis"] == "reused_adjudication" for r in rows),
    )


# ---- summary -----------------------------------------------------------------------------

OUTCOMES = {  # column -> (success value, failure value); everything else is not evaluable
    "evidence": ("stage_b_status", "delivered", "not_delivered"),
    "correct": ("stage_c_status", "correct", "incorrect"),
}


def disagreement(values: list[int]) -> float | None:
    """Share of unordered rewrite pairs whose correctness state differs."""
    pairs = list(combinations(values, 2))
    return sum(a != b for a, b in pairs) / len(pairs) if pairs else None


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def bootstrap(per_paper: list[float], resamples: int = 10_000, seed: int = SEED):
    """Percentile interval; one base question per publication, so papers are the clusters."""
    if len(per_paper) < 2:
        return None
    rng = random.Random(seed)
    n = len(per_paper)
    draws = sorted(sum(rng.choices(per_paper, k=n)) / n for _ in range(resamples))
    return [draws[int(0.025 * resamples)], draws[int(0.975 * resamples) - 1]]


def jaccard(sets: list[set]) -> float | None:
    return mean([len(a & b) / len(a | b) for a, b in combinations(sets, 2) if a | b])


def summarize(rows: list[dict]) -> dict:
    papers = Counter((r["item_id"], r["paper_id"]) for r in rows)
    if len({p for _, p in papers}) != len(papers):
        raise SystemExit("the cluster bootstrap assumes one base question per publication")
    by_question: dict[str, dict] = defaultdict(dict)
    for r in rows:
        by_question[r["item_id"]].setdefault((r["ext_id"], r["variant"]), {})[r["condition"]] = r
    result: dict = {"base_questions": len(by_question), "per_question": {}, "outcomes": {}}
    for name, (column, yes, no) in OUTCOMES.items():
        differences, planned, paired = [], 0, 0
        for item, wording in sorted(by_question.items()):
            entry = result["per_question"].setdefault(item, {})
            rewrites = [v for (_, variant), v in wording.items() if variant == "rewrite"]
            planned += len(rewrites)
            # Outcome-specific paired complete cases: both representations evaluable.
            complete = [
                v
                for v in rewrites
                if all(c in v and v[c][column] in (yes, no) for c in REPRESENTATIONS)
            ]
            paired += len(complete)
            stats: dict = {"planned_rewrites": len(rewrites), "paired_evaluable": len(complete)}
            original = next(v for (_, variant), v in wording.items() if variant == "original")
            for c in REPRESENTATIONS:
                values = [int(v[c][column] == yes) for v in complete]
                rate = mean(values)
                base = original.get(c, {}).get(column)
                stats[c] = {
                    "rate": rate,
                    "pattern": None
                    if not values
                    else "all_success"
                    if all(values)
                    else "all_failure"
                    if not any(values)
                    else "mixed",
                    "pairwise_disagreement": disagreement(values),
                    "change_vs_original": None
                    if rate is None or base not in (yes, no)
                    else rate - (base == yes),
                }
            if complete:
                stats["jats_minus_pdf"] = stats["JATS"]["rate"] - stats["PDF_DOCLING"]["rate"]
                differences.append(stats["jats_minus_pdf"])
            entry[name] = stats
        result["outcomes"][name] = {
            "planned_rewrites": planned,
            "paired_evaluable_rewrites": paired,
            "contributing_base_questions": len(differences),
            "mean_jats_minus_pdf": mean(differences),
            "bootstrap_95": bootstrap(differences),
        }
    for item, wording in by_question.items():
        for c in REPRESENTATIONS:
            chosen = [
                v[c] for (_, variant), v in wording.items() if variant == "rewrite" and c in v
            ]
            result["per_question"][item].setdefault("overlap", {})[c] = {
                kind: jaccard([set(r[f"{kind}_chunk_ids"].split()) for r in chosen])
                for kind in ("candidate", "included")
            }
    return result


def apply_decisions(rows: list[dict], decisions: list[dict]) -> list[dict]:
    """Researcher decisions per review group. Only pending or adjudicable non-evaluable rows can change."""
    by_group = {d["group"]: d["status"] for d in decisions}
    if len(by_group) != len(decisions):
        raise SystemExit("one decision per review group")
    for r in rows:
        if r["stage_b_status"] == "pending_review":
            r["stage_b_status"] = by_group.get(r["stage_b_group"], "pending_review")
        if (
            r["stage_c_status"] == "non_evaluable"
            and r["stage_c_group"]
            and not r.get("stage_c_basis")
        ):
            r["stage_c_status"] = by_group.get(r["stage_c_group"], "non_evaluable")
    return rows


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def analyze(args) -> None:
    decisions = read_csv(args.decisions) if args.decisions else []
    rows = apply_decisions(read_csv(args.rows), decisions)
    write_new(args.out, dump(summarize(rows)))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = {
        "select-dev": (select_dev, ["view", "out"]),
        "select-final": (select_final, ["contexts", "items", "out"]),
        "check": (check, ["base", "candidates", "out"]),
        "import-candidates": (import_candidates, ["base", "out-dir"]),
        "shortfall": (shortfall, ["base", "ledger", "packet"]),
        "supplement-base": (supplement_base, ["base", "ledger", "packet", "out-dir"]),
        "freeze": (freeze, ["base", "packet", "out"]),
        "contexts": (
            contexts,
            ["manifest", "collection", "collection-contexts", "tokenizer-root", "out"],
        ),
        "evaluate": (evaluate, ["contexts", "results", "items", "out"]),
        "analyze": (analyze, ["rows", "out"]),
    }
    sub = parser.add_subparsers(dest="command", required=True)
    for name, (function, required) in commands.items():
        p = sub.add_parser(name)
        p.set_defaults(function=function)
        for flag in required:
            p.add_argument(f"--{flag}", type=Path, required=True)
        if name == "import-candidates":
            p.add_argument("--candidates", type=Path, nargs="+", required=True)
            p.add_argument("--items", type=Path, help="benchmark items for leakage screening")
            p.add_argument("--decisions", type=Path, help="earlier decided packet to carry over")
        if name in ("shortfall", "supplement-base"):
            p.add_argument("--per-question", type=int, default=30)
        if name == "supplement-base":
            p.add_argument("--prompt-id", choices=("supp1", "supp2"), default="supp1")
            p.add_argument("--instructions", type=Path, help="JSON item_id -> instruction (supp2)")
            p.add_argument(
                "--rounds", type=Path, help="JSON item_id -> rounds (explicit allocation)"
            )
        if name == "check":
            p.add_argument("--items", type=Path, help="benchmark items for leakage screening")
        if name == "freeze":
            p.add_argument("--per-question", type=int, required=True)
            p.add_argument("--smoke", action="store_true")
        if name == "evaluate":
            p.add_argument("--stage-b", type=Path, help="published evaluation records to reuse")
            p.add_argument("--published-root", type=Path, help="root of the Stage B contexts")
            p.add_argument("--stage-b-per-question", type=int, choices=(10, 20, 30))
            p.add_argument("--adjudications", type=Path, help="published evaluation root (Stage C)")
        if name == "analyze":
            p.add_argument("--decisions", type=Path, help="CSV with columns group,status")
    args = parser.parse_args(argv)
    args.function(args)


if __name__ == "__main__":
    main()
