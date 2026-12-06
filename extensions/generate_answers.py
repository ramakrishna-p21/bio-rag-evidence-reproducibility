"""Generate extension observations (and rewrite candidates) with the frozen Qwen3-8B settings.

    python extensions/generate_answers.py run --contexts F --contexts-sha256 H --prompt F --seeds F \
        --tokenizer-root DIR --model-root DIR --device cuda:0 --out DIR [--replay N]
    python extensions/generate_answers.py rewrite --job LABEL:BASE:ROUNDS [--job ...] [--first-round K] [--only IDS] \
        --model-root DIR --tokenizer-root DIR --device cuda:0 --out DIR

Rendering, decoding, model loading and parsing are the campaign's own functions. A completed
observation is written once and never repeated; only operational failures are retried.
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_generation as campaign

from biorag_repro.core.hashing import canonical_json_bytes, sha256_bytes, sha256_file
from biorag_repro.generation.config import resolve_generator_config
from biorag_repro.generation.model_snapshot import inventory_snapshot
from biorag_repro.generation.parsing import parse_output
from biorag_repro.generation.prompt import InputRenderer, PromptArtifact
from biorag_repro.generation.seeds import (
    GenerationSeedRegistry,
    check_seeds_for_configuration,
)

CONFIG = ROOT / "configs/production/confirmatory.toml"
CONFIG_SHA256 = "f35ca84fbbcf20a4edada1c9d4bc2595fb7f0b49f8cfa3500d589e01e048e20c"
MODEL_MANIFEST_SHA256 = "4a133fa0d16ea3fdd42e987d7aa5135f3f8562ce45c55bf478b2f777f53e6fad"
MAX_ATTEMPTS = 3
REWRITE_PROMPT = (
    "Rewrite the question below in {count} different ways, as a careful scientific editor "
    "would. Each rewrite must ask for exactly the same information and expect exactly the same "
    "answer. Keep every number, unit, name, abbreviation, identifier, condition and qualifier "
    "unchanged. Do not add information, examples or any hint of an answer.\n"
    "Make the rewrites differ in structure, not just in synonyms. Across the set, vary: the "
    "opening word (What, Which, How, In what way, To what extent, According to ...); active "
    "versus passive voice; the order of clauses and of the condition and the quantity asked "
    "for; noun phrase versus verb phrase; a direct question versus an indirect one "
    "('Report ...' is not allowed, each must remain a question). Use at most one synonym "
    "swap per rewrite, never replace a technical term with a looser one, and do not repeat "
    "a structure used by another rewrite.\n"
    "Return only a JSON array of {count} strings.\n\nQuestion: {question}"
)
SUPPLEMENTARY_PROMPT = (
    "Rewrite the question below in {count} different ways. Each rewrite must preserve the exact "
    "information need and expect the same type of answer. Keep every number, unit, name, "
    "abbreviation, identifier, condition and qualifier unchanged, and do not add information, "
    "examples or any hint of an answer.\n"
    "Vary the wording freely: use different vocabulary where it is a faithful equivalent, and "
    "restructure the grammar (clause order, voice, noun versus verb phrases, how the condition "
    "and the quantity asked for are placed). Do not change the opening word or the question "
    "form unless the meaning stays exactly the same; a change of form that shifts what is "
    "asked is worse than keeping the original form. Never replace a technical term with a "
    "looser one. Each rewrite must remain a single question and differ from every other "
    "rewrite.\n"
    "These wordings were already produced; do not repeat or closely paraphrase any of them:\n"
    "{exclusions}\n"
    "Return only a JSON array of {count} strings.\n\nQuestion: {question}"
)
SUPPLEMENTARY_PROMPT_2 = SUPPLEMENTARY_PROMPT.replace(
    "These wordings were already produced;",
    "Requirement specific to this question, which every rewrite must satisfy: {instruction}\n"
    "These wordings were already produced;",
)
PROMPTS = {"r1": REWRITE_PROMPT, "supp1": SUPPLEMENTARY_PROMPT, "supp2": SUPPLEMENTARY_PROMPT_2}
SAMPLING = {"do_sample": True, "temperature": 0.8, "top_p": 0.95, "top_k": 0, "seed": 20261201}


def plan(records: list[dict], config_sha256: str) -> dict[str, dict]:
    keyed = {}
    for r in records:
        identity = [r["ext_id"], r["condition"], r["context_sha256"], r["question"], config_sha256]
        keyed[sha256_bytes(canonical_json_bytes(identity))] = r
    if len(keyed) != len(records):
        raise SystemExit("an observation is planned twice")
    return keyed


def pending(keys: list[str], out: Path) -> list[str]:
    """Keys without a completed result and with attempts left."""
    return [
        k
        for k in keys
        if not (out / "results" / f"{k}.json").exists()
        and len(list((out / "failures").glob(f"{k}.*.json"))) < MAX_ATTEMPTS
    ]


def observe(key: str, record: dict, out: Path, call) -> bool:
    """One attempt. `call()` returns the generation facts; its answer is never judged here."""
    base = {
        "observation_key": key,
        **{k: record[k] for k in ("ext_id", "item_id", "paper_id", "variant", "condition")},
        "context_sha256": record["context_sha256"],
    }
    try:
        facts = call()
    except Exception as error:  # noqa: BLE001
        n = len(list((out / "failures").glob(f"{key}.*.json"))) + 1
        failure = {**base, "status": "operational_failure", "kind": campaign.failure_kind(error)}
        campaign.write_once(
            out / "failures" / f"{key}.{n}.json",
            campaign.dump({**failure, "detail": f"{type(error).__name__}: {error}"[:500]}),
        )
        return False
    parsed = parse_output(facts["raw"], "short_answer_json_v1")
    campaign.write_once(
        out / "results" / f"{key}.json",
        campaign.dump(
            {
                **base,
                **facts,
                "status": "completed",
                "parse_status": parsed.parse_status,
                "answer": parsed.answer,
                "abstained": parsed.abstained,
            }
        ),
    )
    return True


def run(args) -> None:
    import torch

    if sha256_file(args.contexts) != args.contexts_sha256:
        raise SystemExit("the contexts file differs from the trusted SHA-256")
    package = json.loads(args.contexts.read_bytes())
    if package["scope"] == "final_test" and package["manifest_status"] != "researcher_accepted":
        raise SystemExit("final-test generation needs a researcher-accepted manifest")
    config = resolve_generator_config(CONFIG.read_bytes())
    if config.configuration_sha256 != CONFIG_SHA256:
        raise SystemExit("generator configuration differs from the campaign's")
    prompt = PromptArtifact.model_validate_json(args.prompt.read_bytes())
    seeds = GenerationSeedRegistry.model_validate_json(args.seeds.read_bytes())
    check_seeds_for_configuration(config.settings, seeds)
    renderer = InputRenderer(args.tokenizer_root, config, prompt)
    planned = plan(package["records"], config.configuration_sha256)
    snapshot = inventory_snapshot(args.model_root, config.settings.model.revision)
    if snapshot.manifest_sha256 != MODEL_MANIFEST_SHA256:
        raise SystemExit("model files differ from the campaign's model snapshot")
    device = torch.device(args.device)

    identity = {
        "contexts_sha256": args.contexts_sha256,
        "config_sha256": config.configuration_sha256,
        "model_snapshot": snapshot.model_dump(mode="json"),
        "environment": campaign.environment(device),
        "planned": len(planned),
        "code": campaign.git_state(),
        "extension_runner_sha256": sha256_file(Path(__file__)),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.out / "run.json"
    if not manifest.exists():
        campaign.write_once(manifest, campaign.dump(identity))
    elif json.loads(manifest.read_bytes()) != json.loads(campaign.dump(identity)):
        raise SystemExit("this output directory belongs to another run identity")

    items = {k: campaign.Planned(k, r, 1, config) for k, r in planned.items()}
    start = time.perf_counter()
    model = campaign.load_model(args.model_root, args.device)
    load_seconds = time.perf_counter() - start

    def call(key: str):
        rendered, ids = campaign.prepare(renderer, items[key])
        return campaign.generate(model, renderer.tokenizer, rendered, ids, items[key], seeds)

    todo = pending(list(planned), args.out)
    todo = todo[: args.stop_after] if args.stop_after else todo
    start = time.perf_counter()
    completed = sum(observe(k, planned[k], args.out, lambda k=k: call(k)) for k in todo)
    seconds = time.perf_counter() - start
    summary = {
        "load_seconds": round(load_seconds, 1),
        "attempted": len(todo),
        "completed": completed,
        "generation_wall_seconds": round(seconds, 1),
        "seconds_per_observation": round(seconds / len(todo), 2) if todo else None,
        "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(device)
        if device.type == "cuda"
        else None,
    }
    if args.replay:  # deterministic replay, kept apart from the results
        replays = []
        for key in [k for k in planned if (args.out / "results" / f"{k}.json").exists()][
            : args.replay
        ]:
            first = json.loads((args.out / "results" / f"{key}.json").read_bytes())
            again = call(key)
            same = again["output_token_ids_sha256"] == first["output_token_ids_sha256"]
            replays.append({"observation_key": key, "identical": same})
        summary["replay"] = replays
    with open(args.out / "log.jsonl", "a", encoding="utf-8") as handle:
        handle.write(json.dumps({"at": campaign.utc_now(), **summary}) + "\n")
    print(json.dumps(summary, indent=1))


def call_seed(item_id: str, round_no: int) -> int:
    """Per-call seed from (item, round): any call can be repeated or added without the others."""
    digest = sha256_bytes(f"{SAMPLING['seed']}:{item_id}:{round_no}".encode())
    return int(digest[:8], 16)


def rewrite(args) -> None:
    """Candidates from the question text and the instruction only: no gold, evidence or outputs.

    Each `--job LABEL:BASE:ROUNDS` writes OUT_DIR/candidates_LABEL_r{first}-{last}.json (write-once).
    Rounds are numbered from --first-round, so extra candidates for short questions use new rounds.
    `--prompt-id supp1` uses the supplementary prompt and each base record's `exclude` list
    (earlier wordings of that question only); `supp2` adds the record's `instruction`, written
    from the question text alone.
    """
    import torch
    from transformers import AutoTokenizer, set_seed

    config = resolve_generator_config(CONFIG.read_bytes())
    snapshot = inventory_snapshot(args.model_root, config.settings.model.revision)
    if snapshot.manifest_sha256 != MODEL_MANIFEST_SHA256:
        raise SystemExit("model files differ from the campaign's model snapshot")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_root, local_files_only=True)
    model = campaign.load_model(args.model_root, args.device)
    stop = [tokenizer.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")]
    template = PROMPTS[args.prompt_id]
    identity = {
        "prompt_id": args.prompt_id,
        "model": f"Qwen/Qwen3-8B@{config.settings.model.revision}",
        "model_manifest_sha256": snapshot.manifest_sha256,
        "config_sha256": config.configuration_sha256,
        "sampling": {**SAMPLING, "max_new_tokens": 100 * args.count, "thinking": False},
        "prompt": template,
        "prompt_sha256": sha256_bytes(template.encode()),
        "count_per_call": args.count,
        "environment": campaign.environment(torch.device(args.device)),
        "code": campaign.git_state(),
        "extension_runner_sha256": sha256_file(Path(__file__)),
    }
    only = set(args.only.split(",")) if args.only else None
    args.out.mkdir(parents=True, exist_ok=True)
    for job in args.job:
        label, path, n_rounds = job.split(":")
        job_rounds = range(args.first_round, args.first_round + int(n_rounds))
        base = json.loads(Path(path).read_bytes())["base"]
        base = [b for b in base if only is None or b["item_id"] in only]
        calls, candidates = [], {}
        for b in base:  # fixed order: base order, then round; candidate order follows it
            candidates[b["item_id"]] = []
            if args.prompt_id == "r1":
                user = template.format(count=args.count, question=b["question"])
            else:
                if not b.get("exclude"):
                    raise SystemExit(f"{b['item_id']}: the supplementary prompt needs exclusions")
                listed = "\n".join(f"- {t}" for t in b["exclude"])
                if args.prompt_id == "supp2" and not b.get("instruction"):
                    raise SystemExit(f"{b['item_id']}: supp2 needs a question-specific instruction")
                user = template.format(
                    count=args.count,
                    question=b["question"],
                    exclusions=listed,
                    instruction=b.get("instruction", ""),
                )
            rendered_sha = sha256_bytes(user.encode())
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": user}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            ids = tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids
            ids = ids.to(model.device)
            for r in job_rounds:
                saved = args.out / "calls" / f"{label}_{b['item_id']}_{r}.json"
                if saved.exists():  # resume after a disconnect: a finished call is never redone
                    call = json.loads(saved.read_bytes())
                else:
                    seed = call_seed(b["item_id"], r)
                    set_seed(seed)
                    with torch.inference_mode():
                        out = model.generate(
                            input_ids=ids,
                            attention_mask=torch.ones_like(ids),
                            **{k: v for k, v in SAMPLING.items() if k != "seed"},
                            max_new_tokens=100 * args.count,
                            eos_token_id=stop,
                            pad_token_id=stop[-1],
                        )
                    answer = tokenizer.decode(out[0, ids.shape[1] :], skip_special_tokens=True)
                    parsed = []
                    try:
                        start, end = answer.index("["), answer.rindex("]") + 1
                        parsed = [str(x).strip() for x in json.loads(answer[start:end])]
                    except ValueError:
                        pass  # unparsed text stays visible in `raw`
                    call = {
                        "item_id": b["item_id"],
                        "round": r,
                        "seed": seed,
                        "rendered_prompt_sha256": rendered_sha,
                        "raw": answer,
                        "texts": parsed,
                        "parsed": len(parsed),
                    }
                    saved.parent.mkdir(exist_ok=True)
                    campaign.write_once(saved, campaign.dump(call))
                candidates[b["item_id"]] += call["texts"]
                calls.append(call)
            print(label, b["item_id"], len(candidates[b["item_id"]]), flush=True)
        name = f"candidates_{label}_r{job_rounds[0]}-{job_rounds[-1]}.json"
        campaign.write_once(
            args.out / name,
            campaign.dump(
                {
                    **identity,
                    "label": label,
                    "base_sha256": sha256_file(Path(path)),
                    "questions": {b["item_id"]: b["question"] for b in base},
                    "exclusions": {b["item_id"]: b.get("exclude", []) for b in base},
                    "instructions": {b["item_id"]: b.get("instruction", "") for b in base},
                    "rounds": [job_rounds[0], job_rounds[-1]],
                    "candidates": candidates,  # ordered: base order, round, position in the reply
                    "calls": calls,
                    "generator": f"{identity['model']} sampled {identity['sampling']}",
                }
            ),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name, function, flags in (
        ("run", run, ["contexts", "prompt", "seeds", "tokenizer-root", "model-root", "out"]),
        ("rewrite", rewrite, ["tokenizer-root", "model-root", "out"]),
    ):
        p = sub.add_parser(name)
        p.set_defaults(function=function)
        for flag in flags:
            p.add_argument(f"--{flag}", type=Path, required=True)
        p.add_argument("--device", required=True)
        if name == "run":
            p.add_argument("--contexts-sha256", required=True)
            p.add_argument("--stop-after", type=int)
            p.add_argument("--replay", type=int, default=0)
        else:
            p.add_argument("--job", action="append", required=True, help="LABEL:BASE_FILE:ROUNDS")
            p.add_argument("--count", type=int, default=10)
            p.add_argument("--prompt-id", choices=sorted(PROMPTS), default="r1")
            p.add_argument("--first-round", type=int, default=1)
            p.add_argument("--only", help="comma-separated item ids (for supplements)")
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
