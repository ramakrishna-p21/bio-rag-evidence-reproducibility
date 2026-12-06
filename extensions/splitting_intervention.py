"""Targeted oversized-paragraph splitting intervention. No judgment is made here.

    devcheck   split development publications only; invariants and a boundary sample
    freeze     hash the design specification, configuration and splitting code
    baseline   reproduce original chunking, indexes, 610 rankings and 610 contexts, and the census
    build      intervention chunks, indexes, rankings and contexts for all 610 combinations
    review     exact Stage B reuse inventory and masked packets for the remaining contexts
    verify     independent checks of the written outputs
    package    upload ZIP: amendment, authorization and one masked review batch

All outputs are write-once under --out (default D/<splitting>). Historical artifacts are only read.
"""

import argparse
import json
import platform
import re
import sys
import zipfile
from collections import Counter, defaultdict
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import deferred_arms
import deferred_correctness_prepare
import locations as L
import oversized_unit_census
import paragraph_splitting as split
import reformulation_study
from oversized_unit_census import csv_text, quantiles

from biorag_repro.core.hashing import canonical_json_bytes, sha256_bytes, sha256_file
from biorag_repro.core.manifest import ArtifactRef
from biorag_repro.core.storage import read_project_json, serialize_project_json
from biorag_repro.evaluation import final_test
from biorag_repro.evaluation.stage_a import item_digest
from biorag_repro.retrieval import bm25, chunking, context
from biorag_repro.retrieval.models import (
    Bm25Index,
    ChunkSet,
    ConfigurationRef,
    ContextRecord,
    Phase5Configuration,
    RankedRetrieval,
)
from biorag_repro.retrieval.storage import record_ref
from biorag_repro.retrieval.validation import load_configuration, validate_chunk_contributors

REPO = L.REPOSITORY
DATA = L.EXTENSION_DATA
ORIG = L.ORIGINAL_REPOSITORY
RD = L.ORIGINAL_DATA
FINAL = RD / "evaluation/final_test"
PUBLISHED = FINAL / "stage_b_inputs_seed731902/published"
CONTEXTS = FINAL / "stage_b_inputs_seed731902/contexts.json"
STAGE_A = FINAL / "stage_a_published_seed20261124"
ITEMS = RD / "benchmark/releases/benchmark_v1/items.jsonl"
PACKET = FINAL / "stage_b_packet_seed731902"
TABLE = STAGE_A / (
    "analysis/analysis_table/"
    "drv_9b50643706ddbab70c4fe5c274a1ef83c5a95784d44d2730ef2365abe6945ff1.csv"
)
REPS = reformulation_study.REPRESENTATIONS
SEED = 20261203
BATCH = 50
FROZEN_FILES = (
    "extensions/paragraph_splitting.py",
    "src/biorag_repro/retrieval/chunking.py",
    "src/biorag_repro/retrieval/bm25.py",
    "src/biorag_repro/retrieval/context.py",
    "tests/test_paragraph_splitting.py",
)
PACKAGES = ("rank-bm25", "tokenizers", "transformers", "huggingface-hub", "pydantic")
LEAKS = re.compile(
    r"PDF_DOCLING|\bobs_[0-9a-f]{12}|\bdrv_[0-9a-f]{12}|\bq_[0-9a-f]{32}|\brun_cb6|\bb_[0-9a-f]{24}"
    r"|stage_[abc]_status|@gmail"
)

Checks = deferred_correctness_prepare.Checks


def jsonl(values) -> str:
    return "".join(json.dumps(v, ensure_ascii=False, sort_keys=True) + "\n" for v in values)


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(x) for x in handle.read().split("\n") if x]


def environment() -> dict:
    return {"python": platform.python_version(), **{p: version(p) for p in PACKAGES}}


def env_args():
    rp = ORIG
    return argparse.Namespace(
        published=PUBLISHED,
        canonical_root=rp / "artifacts/phase8",
        extra_canonical_roots=[
            L.PILOT_ROOT,
            L.PILOT_ROOT / "dev35",
            rp / "artifacts/phase4_pass_c/p027_pair",
            rp / "artifacts/phase4_publication_authorization_stage1/p027_reproduction",
        ],
        bge_root=rp / "models/bge-base-en-v1.5/a5beb1e3e68b9ab74eb54cfd186867f64f240e1a",
        qwen_root=rp / "models/qwen3-8b-tokenizer/b968826d9c46dd6066d109eabc6255188de91218",
        table=TABLE,
    )


class Corpus:
    """The retained confirmatory collection and its canonical documents."""

    def __init__(self):
        if sha256_file(CONTEXTS) != deferred_arms.CONTEXTS_SHA256:
            raise SystemExit("contexts.json is not the frozen file")
        self.env = oversized_unit_census.Env(env_args())
        self.package = self.env.pkg
        self.records = [r for r in self.package["records"] if r["matrix_arm"] == "confirmatory"]
        self._counter = None

    def chunk_sets(self, representation):
        _, index = self.env.index(representation)
        for ref in index.chunk_sets:
            value = read_project_json(PUBLISHED / ref.logical_ref, ref.sha256, ChunkSet)
            settings = load_configuration(value.configuration, PUBLISHED)
            if self._counter is None:
                self._counter = chunking.load_construction_counter(settings, self.env.bge_root)
            yield value, settings, self.env.canonical(value.input.canonical), self._counter


def development_papers() -> set[str]:
    lines = ITEMS.read_text(encoding="utf-8").splitlines()
    values = [json.loads(x) for x in lines]
    final = {v["paper_id"] for v in values if v["split"] == "final_test"}
    return {v["paper_id"] for v in values if v["split"] == "development"} - final


def items() -> tuple[dict, dict]:
    if sha256_file(ITEMS) != reformulation_study.BENCHMARK_ITEMS_SHA256:
        raise SystemExit("items.jsonl is not the frozen release")
    raw = {}
    for line in ITEMS.read_text(encoding="utf-8").splitlines():
        value = json.loads(line)
        raw[value["item_id"]] = value
    return raw, {k: deferred_arms.BenchmarkItem.model_validate(v) for k, v in raw.items()}


def intervention_configuration(base: Phase5Configuration) -> tuple[ConfigurationRef, str]:
    """The original construction settings with the segmenting unit policy, as its own identity."""
    settings = base.model_copy(update={"unit_policy": chunking.SENTENCE_SEGMENTS})
    content = serialize_project_json(settings, Phase5Configuration)
    resolved = sha256_bytes(canonical_json_bytes(settings.model_dump()))
    artifact = ArtifactRef(
        artifact_id="configuration_" + resolved,
        logical_ref="intervention_chunking_config.json",
        sha256=sha256_bytes(content),
    )
    return ConfigurationRef(artifact=artifact, resolved_sha256=resolved), content.decode()


def balanced_markup(text: str) -> bool:
    """Derived inline tags and field wrappers open and close inside the same fragment."""
    stack: list[str] = []
    for match in re.finditer(r"<(/?)([^<>\s]+)>|\[(/?)([a-z_]+)\]", text):
        close, name = (match[1], match[2]) if match[2] else (match[3], match[4])
        if not close:
            stack.append(name)
        elif stack and stack[-1] == name:
            stack.pop()
        else:
            return False
    return not stack


def apply_split(corpus: Corpus, representation: str, keep, checks: Checks):
    """Split every eligible paragraph of the selected publications; chunk, paragraph, fragment,
    and residual rows."""
    chunks, paragraphs, fragments, residuals = [], [], [], []
    config_text = None
    for value, settings, document, count in corpus.chunk_sets(representation):
        paper = value.input.paper_id
        if not keep(paper):
            continue
        cfg, config_text = intervention_configuration(settings)
        results, occurrences = split.split_document(
            document, value.input, settings.chunking_algorithm, count
        )
        recorded = {
            d.unit_id: d
            for d in value.diagnostics
            if d.code == "oversized" and d.kind == split.KIND
        }
        if {u.unit_id for u, _ in results} != set(recorded) or any(
            recorded[u.unit_id].actual_tokens != r.original_tokens
            or recorded[u.unit_id].rendered_text != u.context + u.text
            for u, r in results
        ):
            checks.add(f"eligible paragraphs equal recorded exclusions {representation} {paper}", 0)
        for unit, result in results:
            body = result.body
            made = []
            for n, f in enumerate(result.fragments, 1):
                chunk = split.fragment_chunk(f, value.input, cfg)
                validate_chunk_contributors(chunk, document, occurrences)
                cid = split.chunk_id(chunk)
                if count(chunk.rendered_text) != f.tokens or f.tokens > split.LIMIT:
                    checks.add(f"fragment token limit {cid}", False, str(f.tokens))
                made.append((cid, chunk))
                fragments.append(
                    {
                        "chunk_id": cid,
                        "representation": representation,
                        "paper_id": paper,
                        "unit_id": unit.unit_id,
                        "ordinal": n,
                        "of": len(result.fragments),
                        "body_start": f.start,
                        "body_end": f.end,
                        "unit_text_start": len(result.prefix) + f.start,
                        "unit_text_end": len(result.prefix) + f.end,
                        "bge_tokens": f.tokens,
                        "markup_balanced": balanced_markup(body[f.start : f.end]),
                        "text_sha256": sha256_bytes(chunk.rendered_text.encode()),
                        "occurrence_ranges": json.dumps(f.occurrence_ranges),
                    }
                )
            chunks += [c for _, c in made]
            for n, r in enumerate(result.residuals, 1):
                residuals.append(
                    {
                        "representation": representation,
                        "paper_id": paper,
                        "unit_id": unit.unit_id,
                        "ordinal": n,
                        "body_start": r.start,
                        "body_end": r.end,
                        "bge_tokens_with_context": r.tokens,
                        "reason": r.reason,
                        "text_sha256": sha256_bytes(body[r.start : r.end].encode()),
                    }
                )

            def solid(s, e):
                return len("".join(body[s:e].split()))  # noqa: B023

            total = solid(0, len(body))
            kept = sum(solid(f.start, f.end) for f in result.fragments)
            left = sum(solid(r.start, r.end) for r in result.residuals)
            if kept + left != total:
                checks.add(f"source coverage {unit.unit_id}", False, f"{kept}+{left}!={total}")
            paragraphs.append(
                {
                    "representation": representation,
                    "paper_id": paper,
                    "unit_id": unit.unit_id,
                    "original_bge_tokens": result.original_tokens,
                    "sentences": result.sentences,
                    "fragments": len(result.fragments),
                    "residual_sentences": len(result.residuals),
                    "outcome": "fully_indexed"
                    if not result.residuals
                    else ("partly_indexed" if result.fragments else "wholly_residual"),
                    "source_characters": total,
                    "indexed_characters": kept,
                    "residual_characters": left,
                    "content_occurrences": sum(
                        1 for c in unit.contributors if c.usage == "content"
                    ),
                }
            )
    return chunks, paragraphs, fragments, residuals, config_text


# ---- development validation and freeze -------------------------------------------------------


def devcheck(args) -> None:
    corpus, checks, papers = Corpus(), Checks(), development_papers()
    out = args.out / "validation_dev"
    summary, sample = {"publications": sorted(papers)}, []
    for rep in REPS:
        chunks, paragraphs, fragments, residuals, _ = apply_split(
            corpus, rep, papers.__contains__, checks
        )
        agree = compared = 0
        for value, settings, document, count in corpus.chunk_sets(rep):
            if value.input.paper_id not in papers:
                continue
            results, occurrences = split.split_document(
                document, value.input, settings.chunking_algorithm, count
            )
            by_id = {o.occurrence_id: o for o in occurrences}
            for unit, result in results:
                if result.residuals:
                    continue
                pieces, _ = chunking.segment_oversized_prose(unit, by_id, count, split.LIMIT)
                compared += 1
                agree += [p.context + p.text for p in pieces] == [
                    f.text for f in result.fragments
                ] and [p.contributors for p in pieces] == [f.contributors for f in result.fragments]
            for unit, result in results:
                for a, b in zip(result.fragments, result.fragments[1:]):
                    sample.append(
                        {
                            "representation": rep,
                            "paper_id": value.input.paper_id,
                            "unit_id": unit.unit_id,
                            "before_boundary": result.body[max(a.start, a.end - 90) : a.end],
                            "after_boundary": result.body[b.start : b.start + 60],
                        }
                    )
        checks.add(
            f"{rep}: equal to the repository segmenter when nothing is residual",
            agree == compared,
            f"{agree}/{compared}",
        )
        summary[rep] = {
            "eligible_paragraphs": len(paragraphs),
            "outcomes": dict(Counter(p["outcome"] for p in paragraphs)),
            "fragments": len(chunks),
            "fragment_tokens": quantiles([f["bge_tokens"] for f in fragments]),
            "unbalanced_markup_fragments": sum(not f["markup_balanced"] for f in fragments),
            "residual_reasons": dict(Counter(r["reason"] for r in residuals)),
            "compared_with_repository_segmenter": compared,
        }
    reformulation_study.write_new(
        out / "development_summary.json", reformulation_study.dump(summary)
    )
    reformulation_study.write_new(out / "development_boundaries.csv", csv_text(sample))
    reformulation_study.write_new(out / "development_checks.json", reformulation_study.dump(checks))
    print(json.dumps(summary, indent=1))


def freeze(args) -> None:
    design = args.out / "design"
    spec = design / "INTERVENTION_DESIGN.md"
    dev = args.out / "validation_dev/development_summary.json"
    config = {
        "id": "pass15a_oversized_paragraph_sentence_splitting_v1",
        "frozen_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "status": "exploratory, post hoc, motivated by observed final-test results",
        "specification_sha256": sha256_file(spec),
        "development_validation_sha256": sha256_file(dev),
        "files_sha256": {f: sha256_file(REPO / f) for f in FROZEN_FILES},
        "environment": environment(),
        "unit_kind": split.KIND,
        "bge_token_limit": split.LIMIT,
        "bm25": {
            "k1": 1.5,
            "b": 0.75,
            "epsilon": 0.25,
            "tokenizer": bm25.PATTERN,
            "statistics": "per representation over all 50 publications",
        },
        "retrieval": {
            "scope": "designated_paper",
            "candidates": 20,
            "tie_break": "descending score, then ascending chunk artifact id",
        },
        "packing": {
            "policy": context.POLICY,
            "budget_qwen_tokens": 2048,
            "stop": "first_nonfitting",
        },
        "population": {
            "items": 305,
            "representations": list(REPS),
            "combinations": 610,
            "comparator": "original confirmatory repeat 1",
        },
        "review_packet_seed": SEED,
        "review_batch_size": BATCH,
    }
    reformulation_study.write_new(
        design / "intervention_config.json", reformulation_study.dump(config)
    )
    reformulation_study.write_new(
        design / "DESIGN_FREEZE.sha256",
        "".join(
            f"{sha256_file(design / n)}  {n}\n"
            for n in ("INTERVENTION_DESIGN.md", "intervention_config.json")
        ),
    )


def frozen_config(out: Path) -> dict:
    design = out / "design"
    for line in (design / "DESIGN_FREEZE.sha256").read_text().splitlines():
        digest, name = line.split()
        if sha256_file(design / name) != digest:
            raise SystemExit(f"frozen design file changed: {name}")
    config = json.loads((design / "intervention_config.json").read_bytes())
    for name, digest in config["files_sha256"].items():
        if not (REPO / name).is_file():
            raise SystemExit(
                f"frozen file {name} is not in this checkout (renamed when the extensions were "
                "consolidated); the design-freeze check needs the original extension checkout"
            )
        if sha256_file(REPO / name) != digest:
            raise SystemExit(f"frozen code changed since the design freeze: {name}")
    if config["environment"] != environment():
        raise SystemExit("software versions differ from the frozen design")
    return config


# ---- baseline --------------------------------------------------------------------------------


def make_index(frozen: Bm25Index, chunks: list) -> tuple[Bm25Index, list]:
    """Every field derived from chunks, recomputed; BM25 parameters and tokenizer as frozen."""
    pairs = sorted(((record_ref(c).artifact_id, c) for c in chunks), key=lambda p: p[0])
    ordered = [c for _, c in pairs]
    corpus = [bm25.tokenize(c.rendered_text) for c in ordered]
    value = frozen.model_copy(
        update={
            "chunk_paper_ids": [c.input.paper_id for c in ordered],
            "ordered_chunk_ids": [i for i, _ in pairs],
            "tokenized_corpus": corpus,
            "statistics": bm25.statistics(bm25.scorer(corpus)),
        }
    )
    return Bm25Index.model_validate(value.model_dump()), ordered


def identity(index: Bm25Index) -> tuple[ArtifactRef, ArtifactRef]:
    """Record and manifest references; computed once per index because they hash all of it."""
    return record_ref(index), bm25.manifest_ref(index)


def retrieve_and_pack(coll, index, refs, ordered, by_id, item_record, query_id, count):
    index_ref, manifest = refs
    query = bm25.Query(
        query_id=query_id,
        question=item_record["question"],
        scope="designated_paper",
        designated_paper_id=item_record["paper_id"],
    )
    ranked = bm25._rank(
        index,
        ordered,
        query,
        coll.ranked_configuration,
        coll.settings,
        coll.index_settings,
        index_ref,
        manifest,
    )
    decisions, text, tokens, stop = context.pack(
        [by_id[h.chunk.artifact_id] for h in ranked.hits], count
    )
    return ranked, decisions, text, tokens, stop, manifest


def retained(item_record) -> tuple[ContextRecord, RankedRetrieval]:
    ref = item_record["context_record"]
    record = read_project_json(PUBLISHED / ref["logical_ref"], ref["sha256"], ContextRecord)
    ranked = read_project_json(
        PUBLISHED / record.retrieval.logical_ref, record.retrieval.sha256, RankedRetrieval
    )
    return record, ranked


def new_context_record(template: ContextRecord, ranked, manifest, decisions, text, tokens, stop):
    return ContextRecord(
        **{
            **template.model_dump(),
            "retrieval": record_ref(ranked),
            "retrieval_build_manifest": bm25.manifest_ref(ranked, manifest),
            "decisions": decisions,
            "included_chunk_ids": [d.chunk_id for d in decisions if d.decision == "included"],
            "exact_context": text,
            "generator_tokens": tokens,
            "stop_reason": stop,
        }
    )


def baseline(args) -> None:
    frozen_config(args.out)
    corpus, checks = Corpus(), Checks()
    count = context.QwenCounter(corpus.env.qwen_root, context.tokenizer_snapshot())
    raw, _ = items()
    table = {
        (r["item_id"], r["condition"]): r
        for r in reformulation_study.read_csv(TABLE)
        if r["matrix_arm"] == "confirmatory" and r["repeat_index"] == "1"
    }
    checks.add(
        "610 original repeat-1 records",
        len(corpus.records) == len(table) == 610
        and {(r["item_id"], r["condition"]) for r in corpus.records} == set(table),
    )
    census = {
        (r["representation"], r["paper_id"], r["unit_id"]): r
        for r in reformulation_study.read_csv(DATA / f"{L.DIAGNOSTICS}/index/excluded_units.csv")
    }
    numbers: dict = {}
    eligible_seen = {}
    for rep in REPS:
        reproduced, sets, equal = [], 0, 0
        kinds = Counter()
        for value, settings, document, counter in corpus.chunk_sets(rep):
            result = chunking.chunk_document(
                document, value.input, value.configuration, settings, counter
            )
            sets += 1
            equal += result.chunk_set == value
            reproduced += result.chunks
            occurrences = chunking.discover_occurrences(document, value.input.canonical)
            units = chunking.render_units(document, occurrences, settings.chunking_algorithm)
            for d in value.diagnostics:
                kinds[f"{d.code}:{d.kind}"] += 1
            for u in units:
                if split.eligible(u, counter):
                    eligible_seen[rep, value.input.paper_id, u.unit_id] = (
                        counter(u.context + u.text),
                        sha256_bytes((u.context + u.text).encode())[:16],
                    )
        checks.add(
            f"{rep}: 50 chunk sets reproduced exactly", sets == equal == 50, f"{equal}/{sets}"
        )
        with chunking.verified_once():
            coll = reformulation_study.Collection(PUBLISHED, corpus.package, rep)
            index, ordered = make_index(coll.index, reproduced)
            refs = identity(index)
            checks.add(
                f"{rep}: BM25 index rebuilt from reproduced chunks equals the frozen index",
                index == coll.index and refs == (coll.index_ref, coll.index_manifest),
                f"{len(ordered)} chunks",
            )
            by_id = {record_ref(c).artifact_id: c for c in ordered}
            same = Counter()
            for r in (x for x in corpus.records if x["condition"] == rep):
                record, ranked = retained(r)
                new_ranked, decisions, text, tokens, stop, manifest = retrieve_and_pack(
                    coll, index, refs, ordered, by_id, r, ranked.query_id, count
                )
                rebuilt = new_context_record(
                    record, new_ranked, manifest, decisions, text, tokens, stop
                )
                same["n"] += 1
                same["question"] += r["question"] == raw[r["item_id"]]["question"]
                same["ranking"] += new_ranked == ranked
                same["context_record"] += rebuilt == record
                same["context_text"] += text == r["context"] == record.exact_context
                same["context_sha"] += sha256_bytes(text.encode()) == r["context_sha256"]
                same["tokens"] += tokens == int(r["context_tokens"])
                same["analysis_table"] += (
                    table[r["item_id"], rep]["context_artifact"]
                    == r["context_record"]["artifact_id"]
                )
        for key in sorted(same):
            if key != "n":
                checks.add(
                    f"{rep}: {key} reproduced for every combination",
                    same[key] == same["n"] == 305,
                    f"{same[key]}/{same['n']}",
                )
        numbers[rep] = {
            "chunks": len(ordered),
            "diagnostics_by_code_kind": dict(sorted(kinds.items())),
        }
    expected = {
        k: (int(r["bge_tokens_context_plus_text"]), r["text_sha256"])
        for k, r in census.items()
        if r["unit_kind"] == split.KIND
    }
    checks.add(
        "eligible paragraphs equal the diagnostics census (identity, tokens, text hash)",
        eligible_seen == expected,
        f"{len(eligible_seen)}",
    )
    totals = Counter(r["representation"] for r in census.values())
    for rep in REPS:
        recorded = sum(
            n
            for k, n in numbers[rep]["diagnostics_by_code_kind"].items()
            if k.startswith("oversized:")
        )
        checks.add(f"{rep}: oversized census total", recorded == totals[rep], f"{recorded}")
        numbers[rep]["eligible_paragraphs"] = sum(k[0] == rep for k in eligible_seen)
    reformulation_study.write_new(
        args.out / "baseline/baseline_reproduction_receipt.json",
        reformulation_study.dump(
            {
                "all_pass": all(c["pass"] for c in checks),
                "combinations": 610,
                "inputs_sha256": {
                    "contexts.json": sha256_file(CONTEXTS),
                    "analysis_table": sha256_file(TABLE),
                    "items.jsonl": sha256_file(ITEMS),
                    "pass12_excluded_units.csv": sha256_file(
                        DATA / f"{L.DIAGNOSTICS}/index/excluded_units.csv"
                    ),
                },
                "by_representation": numbers,
                "checks": checks,
                "environment": environment(),
            }
        ),
    )


# ---- intervention build ----------------------------------------------------------------------


def build(args) -> None:
    frozen_config(args.out)
    receipt = json.loads((args.out / "baseline/baseline_reproduction_receipt.json").read_bytes())
    if not receipt["all_pass"]:
        raise SystemExit("baseline reproduction has not passed")
    corpus, checks = Corpus(), Checks()
    count = context.QwenCounter(corpus.env.qwen_root, context.tokenizer_snapshot())
    out = args.out / "intervention"
    paragraphs, fragments, residuals, ranking_rows, context_rows = [], [], [], [], []
    rankings, records, contexts, index_summary = [], [], [], {}
    config_text = None
    for rep in REPS:
        new_chunks, p, f, r, config_text = apply_split(corpus, rep, lambda _: True, checks)
        paragraphs += p
        fragments += f
        residuals += r
        with chunking.verified_once():
            coll = reformulation_study.Collection(PUBLISHED, corpus.package, rep)
            index, ordered = make_index(coll.index, [*coll.chunks, *new_chunks])
            by_id = {record_ref(c).artifact_id: c for c in ordered}
            added = {record_ref(c).artifact_id for c in new_chunks}
            refs = identity(index)
            checks.add(
                f"{rep}: every original chunk kept unchanged, fragments new and unique",
                set(coll.by_id) <= set(by_id)
                and not added & set(coll.by_id)
                and len(added) == len(new_chunks)
                and len(ordered) == len(coll.chunks) + len(new_chunks)
                and all(by_id[i] == c for i, c in coll.by_id.items()),
            )
            checks.add(
                f"{rep}: every indexed chunk within 384 BGE tokens",
                all(c.construction_tokens <= split.LIMIT for c in ordered),
            )
            old, new = coll.index.statistics, index.statistics
            shared = set(old.idf) & set(new.idf)
            index_summary[rep] = {
                "chunks": {
                    "before": old.corpus_size,
                    "added": len(added),
                    "after": new.corpus_size,
                },
                "average_document_length": {
                    "before": old.average_document_length,
                    "after": new.average_document_length,
                },
                "average_idf": {"before": old.average_idf, "after": new.average_idf},
                "vocabulary": {
                    "before": len(old.idf),
                    "after": len(new.idf),
                    "new_terms": len(set(new.idf) - set(old.idf)),
                },
                "shared_terms_with_changed_idf": sum(old.idf[t] != new.idf[t] for t in shared),
                "shared_terms": len(shared),
                "idf_change_absolute": quantiles([abs(new.idf[t] - old.idf[t]) for t in shared]),
                "base_index": coll.index_ref.model_dump(),
                "intervention_index_record_sha256": refs[0].sha256,
            }
            reformulation_study.write_new(
                out / f"index_{rep}.json", serialize_project_json(index, Bm25Index).decode()
            )
            for item_record in (x for x in corpus.records if x["condition"] == rep):
                before, old_ranked = retained(item_record)
                ranked, decisions, text, tokens, stop, manifest = retrieve_and_pack(
                    coll, index, refs, ordered, by_id, item_record, old_ranked.query_id, count
                )
                after = new_context_record(before, ranked, manifest, decisions, text, tokens, stop)
                key = {
                    "item_id": item_record["item_id"],
                    "paper_id": item_record["paper_id"],
                    "representation": rep,
                }
                a = [h.chunk.artifact_id for h in old_ranked.hits]
                b = [h.chunk.artifact_id for h in ranked.hits]
                both = set(a) & set(b)
                new_ranks = [h.rank for h in ranked.hits if h.chunk.artifact_id in added]
                ranking_rows.append(
                    {
                        **key,
                        "candidates_before": len(a),
                        "candidates_after": len(b),
                        "ranking_identical": a == b,
                        "new_fragments_in_top20": len(new_ranks),
                        "best_new_fragment_rank": min(new_ranks, default=""),
                        "original_candidates_displaced": len(set(a) - set(b)),
                        "original_candidates_entering": len(set(b) - set(a) - added),
                        "shared_candidates_reordered": [x for x in a if x in both]
                        != [x for x in b if x in both],
                        "top1_changed": a[:1] != b[:1],
                    }
                )
                inc_a, inc_b = before.included_chunk_ids, after.included_chunk_ids

                def first_nonfitting(record):
                    return next((d for d in record.decisions if d.decision == "nonfitting"), None)

                na, nb = first_nonfitting(before), first_nonfitting(after)
                context_rows.append(
                    {
                        **key,
                        "context_changed": before.exact_context != after.exact_context
                        or inc_a != inc_b,
                        "tokens_before": before.generator_tokens,
                        "tokens_after": after.generator_tokens,
                        "included_before": len(inc_a),
                        "included_after": len(inc_b),
                        "new_fragments_included": len(set(inc_b) & added),
                        "original_chunks_removed": len(set(inc_a) - set(inc_b)),
                        "original_chunks_added": len(set(inc_b) - set(inc_a) - added),
                        "duplicates_before": sum(
                            d.decision == "duplicate" for d in before.decisions
                        ),
                        "duplicates_after": sum(d.decision == "duplicate" for d in after.decisions),
                        "stop_before": before.stop_reason,
                        "stop_after": after.stop_reason,
                        "first_nonfitting_rank_before": na.rank if na else "",
                        "first_nonfitting_rank_after": nb.rank if nb else "",
                        "first_nonfitting_is_new_fragment": bool(nb and nb.chunk_id in added),
                    }
                )
                if (
                    count(after.exact_context) != after.generator_tokens
                    or after.generator_tokens > 2048
                ):
                    checks.add(f"context budget {item_record['item_id']} {rep}", False)
                rankings.append({**key, "ranked_retrieval": ranked.model_dump(mode="json")})
                records.append({**key, "context_record": after.model_dump(mode="json")})
                contexts.append(
                    {
                        **key,
                        "question": item_record["question"],
                        "context": after.exact_context,
                        "context_sha256": sha256_bytes(after.exact_context.encode()),
                        "context_tokens": after.generator_tokens,
                        "stop_reason": after.stop_reason,
                        "included_chunk_ids": inc_b,
                        "candidate_chunk_ids": b,
                        "context_record_sha256": record_ref(after).sha256,
                    }
                )
        reformulation_study.write_new(
            out / f"new_chunks_{rep}.jsonl",
            jsonl(
                {"chunk_id": record_ref(c).artifact_id, "chunk": c.model_dump(mode="json")}
                for c in new_chunks
            ),
        )
    checks.add("610 intervention contexts", len(contexts) == 610)
    reformulation_study.write_new(out / "intervention_chunking_config.json", config_text)
    reformulation_study.write_new(out / "retrieval.jsonl", jsonl(rankings))
    reformulation_study.write_new(out / "context_records.jsonl", jsonl(records))
    reformulation_study.write_new(
        out / "contexts.json", reformulation_study.dump({"records": contexts})
    )

    tables = args.out / "tables"
    reformulation_study.write_new(tables / "paragraphs.csv", csv_text(paragraphs))
    reformulation_study.write_new(tables / "fragments.csv", csv_text(fragments))
    reformulation_study.write_new(tables / "residual_sentences.csv", csv_text(residuals))
    reformulation_study.write_new(tables / "ranking_changes.csv", csv_text(ranking_rows))
    reformulation_study.write_new(tables / "context_changes.csv", csv_text(context_rows))

    by_paper: dict = defaultdict(Counter)
    for p in paragraphs:
        c = by_paper[p["representation"], p["paper_id"]]
        c.update(
            eligible=1,
            fragments=p["fragments"],
            residual_sentences=p["residual_sentences"],
            source_characters=p["source_characters"],
            indexed_characters=p["indexed_characters"],
            residual_characters=p["residual_characters"],
        )
        c[p["outcome"]] += 1
    columns = (
        "eligible",
        "fully_indexed",
        "partly_indexed",
        "wholly_residual",
        "fragments",
        "residual_sentences",
        "source_characters",
        "indexed_characters",
        "residual_characters",
    )
    reformulation_study.write_new(
        tables / "by_publication.csv",
        csv_text(
            [
                {"representation": r, "paper_id": p, **{k: c[k] for k in columns}}
                for (r, p), c in sorted(by_paper.items())
            ]
        ),
    )
    summary = {}
    for rep in REPS:
        p = [x for x in paragraphs if x["representation"] == rep]
        f = [x for x in fragments if x["representation"] == rep]
        r = [x for x in residuals if x["representation"] == rep]
        k = [x for x in ranking_rows if x["representation"] == rep]
        c = [x for x in context_rows if x["representation"] == rep]
        chars = {
            n: sum(x[n] for x in p)
            for n in ("source_characters", "indexed_characters", "residual_characters")
        }
        summary[rep] = {
            "paragraphs": {
                "eligible": len(p),
                "outcomes": dict(Counter(x["outcome"] for x in p)),
                "publications_with_eligible": len({x["paper_id"] for x in p}),
                "original_tokens": quantiles([x["original_bge_tokens"] for x in p]),
            },
            "fragments": {
                "count": len(f),
                "bge_tokens": quantiles([x["bge_tokens"] for x in f]),
                "unbalanced_markup": sum(not x["markup_balanced"] for x in f),
            },
            "residual": {
                "sentences": len(r),
                "reasons": dict(Counter(x["reason"] for x in r)),
                "bge_tokens_with_context": quantiles([x["bge_tokens_with_context"] for x in r]),
            },
            "source_coverage": {
                **chars,
                "indexed_share": chars["indexed_characters"] / chars["source_characters"],
            },
            "index": index_summary[rep],
            "ranking": {
                "combinations": len(k),
                "identical_top20": sum(x["ranking_identical"] for x in k),
                "with_new_fragment_in_top20": sum(x["new_fragments_in_top20"] > 0 for x in k),
                "with_shared_candidates_reordered": sum(
                    x["shared_candidates_reordered"] for x in k
                ),
                "top1_changed": sum(x["top1_changed"] for x in k),
                "new_fragments_per_top20": quantiles([x["new_fragments_in_top20"] for x in k]),
                "original_candidates_displaced": quantiles(
                    [x["original_candidates_displaced"] for x in k]
                ),
            },
            "context": {
                "combinations": len(c),
                "changed": sum(x["context_changed"] for x in c),
                "with_new_fragment_included": sum(x["new_fragments_included"] > 0 for x in c),
                "changed_without_new_fragment": sum(
                    x["context_changed"] and not x["new_fragments_included"] for x in c
                ),
                "new_fragments_included_total": sum(x["new_fragments_included"] for x in c),
                "original_chunks_removed_total": sum(x["original_chunks_removed"] for x in c),
                "original_chunks_added_total": sum(x["original_chunks_added"] for x in c),
                "tokens_before": quantiles([x["tokens_before"] for x in c]),
                "tokens_after": quantiles([x["tokens_after"] for x in c]),
                "included_before": quantiles([x["included_before"] for x in c]),
                "included_after": quantiles([x["included_after"] for x in c]),
                "stop_before": dict(Counter(x["stop_before"] for x in c)),
                "stop_after": dict(Counter(x["stop_after"] for x in c)),
                "first_nonfitting_is_new_fragment": sum(
                    x["first_nonfitting_is_new_fragment"] for x in c
                ),
                "with_duplicates_before": sum(x["duplicates_before"] > 0 for x in c),
                "with_duplicates_after": sum(x["duplicates_after"] > 0 for x in c),
            },
        }
    reformulation_study.write_new(
        tables / "computational_summary.json", reformulation_study.dump(summary)
    )
    reformulation_study.write_new(
        args.out / "validation/build_checks.json",
        reformulation_study.dump({"all_pass": all(c["pass"] for c in checks), "checks": checks}),
    )
    print(json.dumps(summary, indent=1))


# ---- reuse and review packets ----------------------------------------------------------------


def view(item: dict, chunks: list) -> dict:
    """The fields of the official `final_test.stage_b_view`, from item and included chunks."""
    return {
        "question": item["question"],
        "evidence_sets": [
            [{"role": c["role"], "text": c["text"]} for c in s["components"]]
            for s in item["evidence_sets"]
        ],
        "chunks": [
            {
                "chunk": f"C{n}",
                "designated_paper": c.input.paper_id == item["paper_id"],
                "text": c.rendered_text,
            }
            for n, c in enumerate(chunks, 1)
        ],
    }


def render_entry(handle: str, v: dict) -> str:
    lines = [
        f"## {handle}",
        f"Question: {v['question']}",
        "Minimum sufficient evidence (any one set suffices):",
    ]
    for s, components in enumerate(v["evidence_sets"]):
        lines.append(f"  set {s}")
        lines += [f"    [{n}] {c['role']}: {c['text']}" for n, c in enumerate(components)]
    lines.append("Supplied context chunks:")
    if not v["chunks"]:
        lines.append("(no chunk was supplied)")
    for c in v["chunks"]:
        lines += [
            f"--- {c['chunk']} (designated_paper: {str(c['designated_paper']).lower()}) ---",
            c["text"],
        ]
    return "\n".join(lines) + "\n\n"


def packet_header() -> str:
    """Task and rules block of the official confirmatory packet, verbatim below a new title."""
    text = (PACKET / "transfer/B0001_B0010_masked.md").read_text(encoding="utf-8")
    block = text[: text.index("## B0001")]
    return "# Stage B whole-context review (masked, seeded order)\n" + block[block.index("\n") :]


def historical(corpus: Corpus, raw: dict, models: dict, checks: Checks):
    """Every approved Stage B judgment, keyed only by the established identity keys."""
    contents = deferred_arms.chunk_contents(PUBLISHED)
    for path in (STAGE_A / "evaluation/stage_b/stage_b_judgment").glob("*.json"):
        if path.name.endswith(".build.json"):
            continue
        j = json.loads(path.read_bytes())
        if j["item_sha256"] != item_digest(models[j["item_id"]]) or j["rules"] != "v2":
            checks.add(f"published judgment frozen reference {path.name}", False)
    exact, _ = reformulation_study.published_stage_b(STAGE_A, PUBLISHED)
    content = deferred_arms.published_content_reuse(STAGE_A, PUBLISHED, contents)
    _, ref_exact, ref_content, _, _ = deferred_correctness_prepare.reformulation_judgments(
        DATA, models, PUBLISHED, contents, checks
    )
    sources = {
        "confirmatory_exact": exact,
        "confirmatory_content": content,
        "reformulation_exact": ref_exact,
        "reformulation_content": ref_content,
    }
    return sources, contents


def review(args) -> None:
    frozen_config(args.out)
    corpus, checks = Corpus(), Checks()
    raw, models = items()
    sources, contents = historical(corpus, raw, models, checks)
    after = json.loads((args.out / "intervention/contexts.json").read_bytes())["records"]
    original = {(r["item_id"], r["condition"]): r for r in corpus.records}
    table = {
        (r["item_id"], r["condition"]): r["stage_b_status"]
        for r in reformulation_study.read_csv(TABLE)
        if r["matrix_arm"] == "confirmatory" and r["repeat_index"] == "1"
    }
    chunks = {}
    for rep in REPS:
        chunks.update(reformulation_study.Collection(PUBLISHED, corpus.package, rep).by_id)
        for row in read_jsonl(args.out / f"intervention/new_chunks_{rep}.jsonl"):
            chunks[row["chunk_id"]] = split.Chunk.model_validate(row["chunk"])

    # The packet view must equal the official one for every original context it can be checked on.
    queue = json.loads((PACKET / "reviewer/queue.json").read_bytes())
    official = {json.dumps(v | {"handle": None}, sort_keys=True) for v in queue}
    found = 0
    for key, r in original.items():
        record, _ = retained(r)
        v = view(raw[key[0]], [chunks[i] for i in record.included_chunk_ids])
        found += json.dumps(v | {"handle": None}, sort_keys=True) in official
    checks.add(
        "packet view equals the official queue entry for all 610 original contexts",
        found == 610,
        f"{found}/610",
    )

    inventory = []
    for r in after:
        key = (r["item_id"], r["representation"])
        o = original[key]
        o_record, _ = retained(o)
        unchanged = (
            r["context"] == o["context"] and r["included_chunk_ids"] == o_record.included_chunk_ids
        )
        text_sha = sha256_bytes(r["context"].encode())
        ekey = reformulation_study.evidence_key(*key, r["included_chunk_ids"], text_sha)
        ckey = deferred_arms.content_key(*key, r["included_chunk_ids"], contents, text_sha)
        hits = {
            name: values[k]
            for name, values in sources.items()
            if (k := ekey if name.endswith("exact") else ckey) and k in values
        }
        statuses = set(hits.values())
        reusable = len(statuses) == 1
        if unchanged:
            category = "unchanged_exact_reuse"
            if hits.get("confirmatory_exact") != table[key] or statuses != {table[key]}:
                checks.add(f"unchanged context reuse {key}", False, json.dumps(hits))
        elif reusable:
            category = "changed_other_historical_reuse"
        else:
            category = "new_review"
        inventory.append(
            {
                "item_id": key[0],
                "representation": key[1],
                "paper_id": r["paper_id"],
                "context_changed": not unchanged,
                "category": category,
                "reused_status": statuses.pop() if category != "new_review" else "",
                "reuse_sources": " ".join(sorted(hits)) if category != "new_review" else "",
                "conflicting_historical_statuses": len(set(hits.values())) > 1,
                "original_stage_b_status": table[key],
                "original_context_sha256": o["context_sha256"],
                "new_context_sha256": r["context_sha256"],
                "stage_b_key": ekey,
                "handle": "",
            }
        )
    checks.add("610 combinations in the inventory", len(inventory) == 610)

    pending = {row["stage_b_key"]: row for row in inventory if row["category"] == "new_review"}
    checks.add(
        "one review entry per pending combination",
        len(pending) == sum(r["category"] == "new_review" for r in inventory),
    )
    by_key = {(r["item_id"], r["representation"]): r for r in after}
    header = packet_header()
    reviewer = args.out / "stage_b_review"
    mapping, entries = [], []
    for n, key in enumerate(final_test.review_order(pending, SEED), 1):
        row = pending[key]
        row["handle"] = handle = f"I{n:04d}"
        r = by_key[row["item_id"], row["representation"]]
        included = [chunks[i] for i in r["included_chunk_ids"]]
        v = view(raw[row["item_id"]], included)
        wrapped = "\n\n".join(f"[evidence]\n{c.rendered_text}\n[/evidence]" for c in included)
        if wrapped != r["context"]:
            checks.add(f"packet chunks are the exact supplied context {handle}", False)
        entries.append({"handle": handle, **v})
        mapping.append(
            {
                "handle": handle,
                "stage_b_key": key,
                "item_id": row["item_id"],
                "representation": row["representation"],
                "paper_id": row["paper_id"],
                "context_sha256": r["context_sha256"],
                "chunk_handles": json.dumps(
                    {f"C{i}": c for i, c in enumerate(r["included_chunk_ids"], 1)}
                ),
            }
        )
    decisions = (ORIG / "DECISIONS.md").read_text(encoding="utf-8")
    protocol = (ORIG / "docs/frozen/EVALUATION_PROTOCOL_V1.md").read_text(encoding="utf-8")
    rules = deferred_correctness_prepare.section(
        decisions, "## 2026-11-11 — Stage B whole-context review rules R1–R7"
    )
    rubric = (
        "\n\n".join(
            [
                "# Stage B rubric (verbatim extracts of the existing rules; nothing added)",
                header.split("\n", 1)[1].strip(),
                deferred_correctness_prepare.section(protocol, "## 3. Stage B"),
                rules[: rules.index("**Why**")].strip(),
            ]
        )
        + "\n"
    )
    batches = []
    for b in range(0, len(entries), BATCH):
        group = entries[b : b + BATCH]
        name = f"batch_{b // BATCH + 1:02d}"
        folder = reviewer / name
        files = {
            "cases.md": header + "".join(render_entry(e["handle"], e) for e in group),
            "queue.json": reformulation_study.dump(group),
            "decisions_template.json": reformulation_study.dump(
                [
                    {
                        "handle": e["handle"],
                        "status": None,
                        "reason": None,
                        "citations": [],
                        "missing_components": [],
                        "unresolved_reason": None,
                        "flags": [],
                        "conflict_citations": [],
                        "rationale": None,
                        "at_utc": None,
                    }
                    for e in group
                ]
            ),
            "RUBRIC.md": rubric,
        }
        for filename, text in files.items():
            # verbatim rule text names development identifiers only
            if filename != "RUBRIC.md" and (leak := LEAKS.search(text)):
                checks.add(f"leak scan {name}/{filename}", False, leak[0])
            reformulation_study.write_new(folder / filename, text)
        reformulation_study.write_new(
            folder / "MANIFEST.sha256",
            "".join(f"{sha256_file(folder / f)}  {f}\n" for f in sorted(files)),
        )
        batches.append(
            {
                "batch": name,
                "first": group[0]["handle"],
                "last": group[-1]["handle"],
                "entries": len(group),
                "items": len({e["question"] for e in group}),
                "context_chunks": sum(len(e["chunks"]) for e in group),
                "cases_md_bytes": len(files["cases.md"].encode()),
            }
        )
    keys = args.out / "stage_b_key_unmasked_DO_NOT_UPLOAD"
    reformulation_study.write_new(keys / "mapping.csv", csv_text(mapping or [{"handle": ""}]))
    reformulation_study.write_new(keys / "reuse_inventory.csv", csv_text(inventory))
    reformulation_study.write_new(reviewer / "batches.csv", csv_text(batches or [{"batch": ""}]))
    counts = Counter(r["category"] for r in inventory)
    text_of = {e["handle"]: " ".join(c["text"] for c in e["chunks"]) for e in entries}
    summary = {
        "combinations": 610,
        "unchanged_contexts_exact_reuse": counts["unchanged_exact_reuse"],
        "changed_contexts_other_historical_reuse": counts["changed_other_historical_reuse"],
        "changed_contexts_requiring_new_review": counts["new_review"],
        "changed_with_conflicting_historical_statuses": sum(
            r["conflicting_historical_statuses"] for r in inventory
        ),
        "unresolved_decisions_carried_through_unchanged_contexts": sum(
            r["category"] == "unchanged_exact_reuse" and r["reused_status"] == "unresolved"
            for r in inventory
        ),
        "unresolved_decisions_reused_for_changed_contexts": sum(
            r["category"] == "changed_other_historical_reuse" and r["reused_status"] == "unresolved"
            for r in inventory
        ),
        "by_representation": {
            rep: dict(Counter(r["category"] for r in inventory if r["representation"] == rep))
            for rep in REPS
        },
        "review": {
            "entries": len(entries),
            "batches": len(batches),
            "distinct_questions": len({r["item_id"] for r in mapping}),
            "publications": len({r["paper_id"] for r in mapping}),
            "questions_pending_in_both_representations": sum(
                n == 2 for n in Counter(r["item_id"] for r in mapping).values()
            ),
            "context_chunks": quantiles([len(e["chunks"]) for e in entries]),
            "context_characters": quantiles([len(t) for t in text_of.values()]),
        },
        "residual_cues": {
            "entries_with_docling_style_wrappers": sum(
                "[qualification " in t or "derived_heading_levels" in t for t in text_of.values()
            ),
            "entries_with_xml_style_inline_tags": sum(
                bool(re.search(r"</?(sup|sub|tex-math|alternatives|\{http)", t))
                for t in text_of.values()
            ),
        },
        "batches": batches,
    }
    reformulation_study.write_new(
        args.out / "tables/review_workload.json", reformulation_study.dump(summary)
    )
    reformulation_study.write_new(
        args.out / "validation/review_checks.json",
        reformulation_study.dump({"all_pass": all(c["pass"] for c in checks), "checks": checks}),
    )
    print(json.dumps(summary, indent=1))


# ---- independent verification ----------------------------------------------------------------


def verify(args) -> None:
    """Re-derive the key properties from the written files without the build's helpers."""
    frozen_config(args.out)
    from rank_bm25 import BM25Okapi

    corpus, checks = Corpus(), Checks()
    qwen = context.QwenCounter(corpus.env.qwen_root, context.tokenizer_snapshot())
    after = {
        (r["item_id"], r["representation"]): r
        for r in json.loads((args.out / "intervention/contexts.json").read_bytes())["records"]
    }
    fragments = reformulation_study.read_csv(args.out / "tables/fragments.csv")
    residuals = reformulation_study.read_csv(args.out / "tables/residual_sentences.csv")
    for rep in REPS:
        coll = reformulation_study.Collection(PUBLISHED, corpus.package, rep)
        texts = {
            i: (
                c.input.paper_id,
                c.rendered_text,
                sorted({k.occurrence_id for k in c.contributors}),
            )
            for i, c in coll.by_id.items()
        }
        originals = len(texts)
        new = read_jsonl(args.out / f"intervention/new_chunks_{rep}.jsonl")
        for row in new:
            c = row["chunk"]
            texts[row["chunk_id"]] = (
                c["input"]["paper_id"],
                c["rendered_text"],
                sorted({k["occurrence_id"] for k in c["contributors"]}),
            )
        parts: dict = defaultdict(list)
        for table, kind in ((fragments, "fragment"), (residuals, "residual")):
            for x in table:
                if x["representation"] == rep:
                    parts[x["paper_id"], x["unit_id"]].append(
                        (int(x["body_start"]), int(x["body_end"]), kind, x)
                    )
        covered = tokens_ok = text_ok = 0
        for value, settings, document, count in corpus.chunk_sets(rep):
            occurrences = chunking.discover_occurrences(document, value.input.canonical)
            units = {
                u.unit_id: u
                for u in chunking.render_units(document, occurrences, settings.chunking_algorithm)
            }
            for (paper, unit_id), group in parts.items():
                if paper != value.input.paper_id:
                    continue
                unit = units[unit_id]
                prefix = ""
                if unit.text.startswith("[qualification "):
                    prefix = unit.text[: unit.text.index("\n") + 1]
                body = unit.text[len(prefix) :]
                rebuilt, cursor = "", 0
                for s, e, kind, x in sorted(group, key=lambda g: g[0]):
                    if s < cursor or body[cursor:s].strip():
                        break
                    rebuilt += body[cursor:e]
                    cursor = e
                    if kind == "fragment":
                        chunk_text = texts[x["chunk_id"]][1]
                        text_ok += chunk_text == unit.context + prefix + body[s:e]
                        tokens_ok += count(chunk_text) <= 384
                    else:
                        text_ok += sha256_bytes(body[s:e].encode()) == x["text_sha256"]
                        tokens_ok += count(unit.context + prefix + body[s:e]) > 384
                covered += rebuilt + body[cursor:] == body and not body[cursor:].strip()
        total = sum(len(g) for g in parts.values())
        checks.add(
            f"{rep}: paragraphs reconstruct from fragments plus residual sentences",
            covered == len(parts),
            f"{covered}/{len(parts)}",
        )
        checks.add(
            f"{rep}: fragment and residual texts match the canonical rendering",
            text_ok == total,
            f"{text_ok}/{total}",
        )
        checks.add(
            f"{rep}: fragments fit 384 and residual sentences do not",
            tokens_ok == total,
            f"{tokens_ok}/{total}",
        )

        ids = sorted(texts)
        token = re.compile(r"\w+|[^\w\s]")
        model = BM25Okapi([token.findall(texts[i][1]) for i in ids], k1=1.5, b=0.75, epsilon=0.25)
        same = pack = 0
        for r in (x for x in corpus.records if x["condition"] == rep):
            n = after[r["item_id"], rep]
            scores = model.get_scores(token.findall(r["question"]))
            top = sorted(
                (-float(s), i)
                for s, i in zip(scores, ids, strict=True)
                if texts[i][0] == r["paper_id"]
            )[:20]
            same += [i for _, i in top] == n["candidate_chunk_ids"]
            expected, included, kept = "", [], []
            for _, i in top:
                if texts[i][1:] in kept:
                    continue
                wrapped = f"[evidence]\n{texts[i][1]}\n[/evidence]"
                proposed = expected + "\n\n" + wrapped if expected else wrapped
                if qwen(proposed) > 2048:
                    break
                expected, included = proposed, [*included, i]
                kept.append(texts[i][1:])
            pack += expected == n["context"] and included == n["included_chunk_ids"]
        checks.add(f"{rep}: top-20 recomputed with a fresh BM25 model", same == 305, f"{same}/305")
        checks.add(f"{rep}: contexts recomputed by independent packing", pack == 305, f"{pack}/305")
        checks.add(f"{rep}: index size", len(ids) == originals + len(new), f"{len(ids)}")

    inventory = reformulation_study.read_csv(
        args.out / "stage_b_key_unmasked_DO_NOT_UPLOAD/reuse_inventory.csv"
    )
    mapping = {
        r["handle"]: r
        for r in reformulation_study.read_csv(
            args.out / "stage_b_key_unmasked_DO_NOT_UPLOAD/mapping.csv"
        )
    }
    seen = {}
    for folder in sorted((args.out / "stage_b_review").glob("batch_*")):
        for line in (folder / "MANIFEST.sha256").read_text().splitlines():
            digest, name = line.split()
            if sha256_file(folder / name) != digest:
                checks.add(f"batch manifest {folder.name}/{name}", False)
        for e in json.loads((folder / "queue.json").read_bytes()):
            seen[e["handle"]] = e
    matched = 0
    for handle, e in seen.items():
        r = after[mapping[handle]["item_id"], mapping[handle]["representation"]]
        matched += (
            "\n\n".join(f"[evidence]\n{c['text']}\n[/evidence]" for c in e["chunks"])
            == r["context"]
        )
    pending = sum(r["category"] == "new_review" for r in inventory)
    checks.add(
        "packets cover exactly the pending combinations with their exact contexts",
        len(seen) == len(mapping) == pending == matched,
        f"{matched}/{pending}",
    )
    original = {(r["item_id"], r["condition"]): r["context"] for r in corpus.records}
    checks.add(
        "changed flag equals a direct comparison with the frozen contexts",
        all(
            (
                original[r["item_id"], r["representation"]]
                != after[r["item_id"], r["representation"]]["context"]
            )
            == (r["context_changed"] == "True")
            for r in inventory
        ),
    )
    checks.add(
        "no new judgment exists in any template",
        all(
            d["status"] is None
            for f in (args.out / "stage_b_review").glob("batch_*/decisions_template.json")
            for d in json.loads(f.read_bytes())
        ),
    )
    reformulation_study.write_new(
        args.out / "validation/independent_verification.json",
        reformulation_study.dump({"all_pass": all(c["pass"] for c in checks), "checks": checks}),
    )


# ---- packaging -------------------------------------------------------------------------------


def package(args) -> None:
    frozen_config(args.out)
    files = {
        f"evaluation/{n}": args.out / "evaluation" / n
        for n in ("INTERVENTION_STAGE_B_AMENDMENT_V1.md", "RESEARCHER_AUTHORIZATION_V1.md")
    }
    folder = args.out / "stage_b_review" / args.batch
    for line in (folder / "MANIFEST.sha256").read_text().splitlines():
        digest, name = line.split()
        if sha256_file(folder / name) != digest:
            raise SystemExit(f"batch file changed: {name}")
        files[f"{args.batch}/{name}"] = folder / name
    files[f"{args.batch}/MANIFEST.sha256"] = folder / "MANIFEST.sha256"
    amendment = sha256_file(files["evaluation/INTERVENTION_STAGE_B_AMENDMENT_V1.md"])
    if amendment not in files["evaluation/RESEARCHER_AUTHORIZATION_V1.md"].read_text():
        raise SystemExit("the authorization form does not name this amendment")
    data = {n: p.read_bytes() for n, p in files.items()}
    data["MANIFEST.sha256"] = "".join(
        f"{sha256_bytes(b)}  {n}\n" for n, b in sorted(data.items())
    ).encode()
    with zipfile.ZipFile(args.zip, "x", zipfile.ZIP_DEFLATED) as archive:
        for name, content in sorted(data.items()):
            archive.writestr(name, content)
    print(f"{args.zip} sha256={sha256_file(args.zip)} files={len(data)}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "command",
        choices=("devcheck", "freeze", "baseline", "build", "review", "verify", "package"),
    )
    parser.add_argument("--out", type=Path, default=DATA / f"{L.SPLITTING}")
    parser.add_argument("--batch", default="batch_01")
    parser.add_argument("--zip", type=Path)
    args = parser.parse_args(argv)
    {
        "devcheck": devcheck,
        "freeze": freeze,
        "baseline": baseline,
        "build": build,
        "review": review,
        "verify": verify,
        "package": package,
    }[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
