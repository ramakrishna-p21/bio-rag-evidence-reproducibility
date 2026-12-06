"""Answer generation on the oversized-paragraph splitting contexts: package, input checks, control gate.

    python extensions/splitting_answers.py prepare   --plan F --out FRESH_DIR     (local, CPU)
    python extensions/splitting_answers.py preflight --package DIR --tokenizer-root DIR
    python extensions/splitting_answers.py guard     --out DIR
    python extensions/splitting_answers.py gate      --package DIR --out DIR

Generation itself is `generate_answers.py run`, unchanged. Inputs identical to original confirmatory
repeat 1 are computational controls: they run first, and nothing else runs unless every one of
them reproduces the retained response. Exploratory and post hoc.
"""

import argparse
import json
import shutil
import subprocess
import tarfile
from pathlib import Path

import generate_answers

from biorag_repro.core.hashing import sha256_bytes, sha256_file
from biorag_repro.generation.config import resolve_generator_config
from biorag_repro.generation.parsing import parse_output
from biorag_repro.generation.prompt import InputRenderer, PromptArtifact, prompt_sha256
from biorag_repro.generation.receipt import token_ids_sha256

campaign = generate_answers.campaign
SETS = ("controls", "changed")
CONTROLS, CHANGED = 165, 445
COMPARED = (
    "rendered_sha256",
    "input_token_ids_sha256",
    "raw",
    "parse_status",
    "answer",
    "abstained",
)
RETRYABLE = ("out_of_memory",)  # the frozen retry policy


def require(ok: bool, message: str) -> None:
    if not ok:
        raise SystemExit(f"check failed: {message}")


def load(path: Path):
    return json.loads(path.read_bytes())


def same(a, b) -> bool:
    """Exact, type-preserving equality (1, 1.0 and true differ)."""
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def compare_controls(baseline: dict, results: Path) -> dict:
    """Every control against its retained original. Missing or differing controls fail the gate."""
    missing, mismatches, token_differences = [], [], []
    for key, original in sorted(baseline.items()):
        path = results / f"{key}.json"
        if not path.exists():
            missing.append(key)
            continue
        new = load(path)
        fields = [f for f in COMPARED if not same(new[f], original[f])]
        if fields:
            mismatches.append(
                {
                    "observation_key": key,
                    "original_observation_key": original["observation_key"],
                    "fields": fields,
                }
            )
        if new["output_token_ids_sha256"] != original["output_token_ids_sha256"]:
            token_differences.append(key)
    return {
        "controls": len(baseline),
        "completed": len(baseline) - len(missing),
        "missing": missing,
        "mismatches": mismatches,
        "output_token_id_differences_reported_only": token_differences,
        "passed": bool(baseline) and not missing and not mismatches,
    }


def blocked_failures(out: Path) -> list[str]:
    """Operational failures the frozen policy does not retry, for observations without a result."""
    found = []
    for path in sorted(out.glob("failures/*.json")):
        failure = load(path)
        done = (out / "results" / f"{failure['observation_key']}.json").exists()
        if not done and failure["kind"] not in RETRYABLE:
            found.append(path.name)
    return found


def renderer_for(tokenizer_root: Path, prompt_path: Path):
    config = resolve_generator_config(generate_answers.CONFIG.read_bytes())
    require(
        config.configuration_sha256 == generate_answers.CONFIG_SHA256, "generator configuration"
    )
    prompt = PromptArtifact.model_validate_json(prompt_path.read_bytes())
    return InputRenderer(tokenizer_root, config, prompt), config, prompt


def render(renderer, record: dict):
    value = renderer.render(record["question"], record["context"], record["context_tokens"])
    ids = renderer.tokenizer(value.rendered_text, add_special_tokens=False)["input_ids"]
    require(token_ids_sha256(ids) == value.input_token_ids_sha256, "token ids of rendered input")
    return value, ids


def expected_of(value) -> dict:
    return {
        k: getattr(value, k) for k in ("rendered_sha256", "input_token_ids_sha256", "input_tokens")
    }


def check_package(package: Path) -> int:
    lines = (package / "SHA256SUMS").read_text().splitlines()
    for line in lines:
        digest, name = line.split(maxsplit=1)
        require(sha256_file(package / name) == digest, f"package file {name}")
    return len(lines)


def preflight(args) -> None:
    """Render every packaged input on this host, before any model is loaded."""
    inputs = args.package / "inputs"
    renderer, config, _ = renderer_for(args.tokenizer_root, inputs / "prompt.json")
    expected = load(inputs / "expected_inputs.json")
    seen = set()
    for name, count in zip(SETS, (CONTROLS, CHANGED), strict=True):
        records = load(inputs / f"contexts_{name}.json")["records"]
        require(len(records) == count, f"{name}: {count} records")
        for key, record in generate_answers.plan(records, config.configuration_sha256).items():
            require(expected_of(render(renderer, record)[0]) == expected[key], f"input {key}")
            seen.add(key)
    require(seen == set(expected), "observation keys")
    print(f"preflight: {len(seen)} rendered inputs and token-id hashes match the package")


def guard(args) -> None:
    found = blocked_failures(args.out)
    require(not found, f"non-retryable operational failures need a decision: {found[:5]}")


def gate(args) -> None:
    baseline = load(args.package / "inputs/control_baseline.json")
    require(len(baseline) == CONTROLS, "control baseline size")
    report = compare_controls(baseline, args.out / "controls/results")
    stamp = campaign.utc_now().replace(":", "")
    campaign.write_once(args.out / "control_gate" / f"{stamp}.json", campaign.dump(report))
    print(json.dumps({k: v if not isinstance(v, list) else len(v) for k, v in report.items()}))
    require(
        report["passed"], "CONTROL GATE FAILED. Keep all outputs; do not generate or score more"
    )


# ---- package (local) -------------------------------------------------------------------------


def originals(request: dict, renderer) -> dict:
    """Retained confirmatory repeat 1: contexts, responses and stored generator inputs, checked
    against their recorded hashes and reproduced by this renderer."""
    import deferred_arms

    contexts_path = Path(request["contexts"])
    require(sha256_file(contexts_path) == deferred_arms.CONTEXTS_SHA256, "frozen original contexts")
    records = {
        (r["item_id"], r["condition"]): r
        for r in load(contexts_path)["records"]
        if r["matrix_arm"] == "confirmatory"
    }
    batch = Path(request["batch"])
    out = {}
    for path in batch.glob("results/*.json"):
        stored = load(path)
        result = stored["generation_result"]
        if result["matrix_arm"] != "confirmatory" or result["repeat_index"] != 1:
            continue
        key = (result["item_id"], result["representation_or_condition"])
        require(key not in out and result["status"] == "completed", f"original result {key}")
        raw_file = batch / result["output"]["logical_ref"]
        require(
            sha256_file(raw_file) == result["output"]["sha256"]
            and raw_file.read_text(encoding="utf-8") == result["raw_output"],
            f"raw {key}",
        )
        ref = stored["generator_input"]
        require(sha256_file(batch / ref["logical_ref"]) == ref["sha256"], f"input record {key}")
        saved = load(batch / ref["logical_ref"])
        value, ids = render(renderer, records[key])
        require(
            value.rendered_sha256 == stored["rendered_sha256"]
            and value.rendered_text == saved["rendered"]["rendered_text"]
            and ids == saved["input_token_ids"] == stored["input_token_ids"],
            f"original input reproduced {key}",
        )
        parsed = parse_output(result["raw_output"], "short_answer_json_v1")
        require(
            (parsed.parse_status, parsed.abstained) == (result["parse_status"], result["abstained"])
            and same(parsed.answer, result["answer"]),
            f"parse {key}",
        )
        out[key] = {
            "record": records[key],
            "result": result,
            "stored": stored,
            "ids": ids,
            "rendered_text": value.rendered_text,
        }
    require(len(out) == 610 and set(out) == set(records), "610 original repeat-1 observations")
    return out


def prepare(args) -> None:
    import reformulation_study
    import splitting_correctness as correctness

    p = correctness.paths()
    out = args.out
    require(not out.exists(), "choose a fresh output directory")
    root = Path(__file__).resolve().parents[1]
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--", "extensions"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    require(not dirty, "commit the implementation before packaging")
    for manifest in (p["intervention"] / "SHA256SUMS", p["intervention"] / "closure/SHA256SUMS"):
        for line in manifest.read_text().splitlines():
            digest, name = line.split(maxsplit=1)
            require(sha256_file(manifest.parent / name) == digest, f"intervention file {name}")
    base = p["base_package"]
    check_package(base)
    request = load(p["request"])
    renderer, config, prompt = renderer_for(
        Path(request["tokenizer_root"]), base / "inputs/prompt.json"
    )
    for name in ("prompt", "seeds"):
        require(
            sha256_file(base / f"inputs/{name}.json") == sha256_file(Path(request[name])),
            f"{name} equals the campaign's",
        )
    original = originals(request, renderer)
    labels = correctness.reproduce_original(original)

    intervention = load(p["intervention"] / "intervention/contexts.json")["records"]
    require(
        len(intervention) == 610
        and {(r["item_id"], r["representation"]) for r in intervention} == set(original),
        "610 intervention contexts, same questions and representations",
    )
    sets, expected, baseline, index = {s: [] for s in SETS}, {}, {}, []
    for c in sorted(intervention, key=lambda c: (c["item_id"], c["representation"])):
        pair = (c["item_id"], c["representation"])
        o = original[pair]
        require(
            c["question"] == o["record"]["question"]
            and c["paper_id"] == o["record"]["paper_id"]
            and sha256_bytes(c["context"].encode()) == c["context_sha256"],
            f"context {pair}",
        )
        record = {
            "ext_id": f"oversized_split:{c['item_id']}",
            "variant": "oversized_paragraph_split",
            "condition": c["representation"],
            **{
                k: c[k]
                for k in (
                    "item_id",
                    "paper_id",
                    "question",
                    "context",
                    "context_sha256",
                    "context_tokens",
                    "context_record_sha256",
                )
            },
        }
        value, ids = render(renderer, record)
        control = c["context"] == o["record"]["context"]
        if control:
            require(
                value.rendered_text == o["rendered_text"] and ids == o["ids"],
                f"control input and token ids {pair}",
            )
        else:
            require(value.rendered_sha256 != o["stored"]["rendered_sha256"], f"changed {pair}")
        name = SETS[0] if control else SETS[1]
        (key,) = generate_answers.plan([record], config.configuration_sha256)
        sets[name].append(record)
        expected[key] = expected_of(value)
        if control:
            r, s = o["result"], o["stored"]
            baseline[key] = {
                "observation_key": r["observation_key"],
                "raw": r["raw_output"],
                **{k: r[k] for k in ("parse_status", "answer", "abstained")},
                **{
                    k: s[k]
                    for k in (
                        "rendered_sha256",
                        "input_token_ids_sha256",
                        "output_token_ids_sha256",
                        "stop_reason",
                    )
                },
            }
        index.append(
            {
                "observation_key": key,
                "item_id": c["item_id"],
                "paper_id": c["paper_id"],
                "representation": c["representation"],
                "input_set": name,
                "original_observation_key": o["result"]["observation_key"],
            }
        )
    require(
        (len(sets["controls"]), len(sets["changed"]), len(expected)) == (CONTROLS, CHANGED, 610),
        "165 control and 445 changed inputs",
    )

    pkg = out / "package"
    pkg.mkdir(parents=True)
    for name in ("environment", "tokenizer"):
        shutil.copytree(base / name, pkg / name)
    for name in ("bootstrap.sh", "repo.bundle"):
        shutil.copy(base / name, pkg / name)
    for name in ("inputs", "extensions", "wheels"):
        (pkg / name).mkdir()
    for name in ("prompt", "seeds"):
        shutil.copy(base / f"inputs/{name}.json", pkg / "inputs")
    require(sha256_file(p["wheel"]) == correctness.WHEEL_SHA256, "rank-bm25 wheel")
    shutil.copy(p["wheel"], pkg / "wheels")
    here = Path(__file__).parent
    shutil.copy(here / "colab_splitting_answers.sh", pkg)
    for name in ("generate_answers.py", "splitting_answers.py"):
        shutil.copy(here / name, pkg / "extensions")

    retrieval = {
        "design": load(p["intervention"] / "design/intervention_config.json")["id"],
        "files_sha256": {
            name: sha256_file(p["intervention"] / name)
            for name in (
                "design/INTERVENTION_DESIGN.md",
                "design/intervention_config.json",
                "intervention/intervention_chunking_config.json",
                "intervention/index_JATS.json",
                "intervention/index_PDF_DOCLING.json",
                "intervention/retrieval.jsonl",
                "intervention/context_records.jsonl",
                "intervention/contexts.json",
                "closure/integrated/intervention_stage_b_integrated_610.csv",
            )
        },
    }
    for name, records in sets.items():
        reformulation_study.write_new(
            pkg / f"inputs/contexts_{name}.json",
            reformulation_study.dump(
                {
                    "scope": "final_test",
                    "manifest_status": "researcher_accepted",
                    "analysis_status": "exploratory_post_hoc",
                    "input_set": name,
                    "intervention_retrieval": retrieval,
                    "records": records,
                }
            ),
        )
    reformulation_study.write_new(
        pkg / "inputs/expected_inputs.json", reformulation_study.dump(expected)
    )
    reformulation_study.write_new(
        pkg / "inputs/control_baseline.json", reformulation_study.dump(baseline)
    )
    reformulation_study.write_new(pkg / "inputs/observations.json", reformulation_study.dump(index))
    identity = {
        "experiment": "oversized-paragraph splitting, answer correctness",
        "status": "exploratory, post hoc; researcher-authorized exception to final-test protection",
        "analysis_plan_sha256": sha256_file(args.plan),
        "generator": {
            "config_sha256": config.configuration_sha256,
            "original_retrieval_config_sha256": config.settings.retrieval_config_sha256,
            "model": f"{config.settings.model.repository}@{config.settings.model.revision}",
            "model_manifest_sha256": generate_answers.MODEL_MANIFEST_SHA256,
            "prompt_sha256": prompt_sha256(prompt),
            "seeds_file_sha256": sha256_file(pkg / "inputs/seeds.json"),
            "environment_lock_sha256": correctness.ENVIRONMENT_LOCK_SHA256,
        },
        "intervention_retrieval": retrieval,
        "original": {
            "run_id": next(iter(original.values()))["result"]["run_id"],
            "contexts_sha256": request["contexts_sha256"],
            "repeat": 1,
        },
        "counts": {"controls": CONTROLS, "changed": CHANGED, "observations": len(expected)},
        "implementation_commit": subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip(),
        "original_label_reproduction": labels,
    }
    reformulation_study.write_new(pkg / "inputs/identity.json", reformulation_study.dump(identity))
    files = sorted(f for f in pkg.rglob("*") if f.is_file())
    reformulation_study.write_new(
        pkg / "SHA256SUMS", "".join(f"{sha256_file(f)}  ./{f.relative_to(pkg)}\n" for f in files)
    )
    check_package(pkg)
    archive = out / "splitting_answers_package.tar.gz"
    with tarfile.open(archive, "x:gz") as tar:
        tar.add(pkg, arcname="package")
    reformulation_study.write_new(
        out / "splitting_answers_package.sha256", f"{sha256_file(archive)}  {archive.name}\n"
    )
    print(json.dumps({k: identity[k] for k in ("counts", "original_label_reproduction")}))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name, function, flags in (
        ("prepare", prepare, ["plan", "out"]),
        ("preflight", preflight, ["package", "tokenizer-root"]),
        ("guard", guard, ["out"]),
        ("gate", gate, ["package", "out"]),
    ):
        command = sub.add_parser(name)
        command.set_defaults(function=function)
        for flag in flags:
            command.add_argument(f"--{flag}", type=Path, required=True)
    args = parser.parse_args(argv)
    args.function(args)


if __name__ == "__main__":
    main()
