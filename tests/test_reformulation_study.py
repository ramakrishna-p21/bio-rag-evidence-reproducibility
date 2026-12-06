"""Question-reformulation extension: identity, selection, screening and outcome states."""

import importlib.util
import io
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(f"ext_{name}", ROOT / "extensions" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


reformulation_study = load("reformulation_study")
generate_answers = load("generate_answers")


def item(n, paper, answer_class="quantitative_value"):
    return {"item_id": f"q_{n}", "paper_id": paper, "answer_class": answer_class, "question": "Q?"}


def test_selection_ignores_order_and_takes_one_question_per_publication():
    items = [item(n, f"P{n % 3:03d}") for n in range(9)]
    chosen = reformulation_study.select(items, {"quantitative_value": 3})
    assert chosen == reformulation_study.select(items[::-1], {"quantitative_value": 3})
    assert len({c["paper_id"] for c in chosen}) == 3
    with pytest.raises(SystemExit, match="infeasible"):
        reformulation_study.select(items, {"quantitative_value": 4})


def test_identity_links_the_base_item_and_pairs_both_representations():
    base = [{**item(1, "P001"), "item_sha256": "a" * 64}]
    wordings = reformulation_study.wordings(base, {"q_1": ["Other Q?"]})
    assert [w["variant"] for w in wordings] == ["original", "rewrite"]
    assert wordings[0]["question"] == "Q?" and wordings[1]["item_id"] == "q_1"
    changed = reformulation_study.wordings(
        [{**base[0], "item_sha256": "b" * 64}], {"q_1": ["Other Q?"]}
    )
    assert changed[0]["ext_id"] != wordings[0]["ext_id"]
    with pytest.raises(SystemExit, match="identical"):
        reformulation_study.wordings(base, {"q_1": ["Other Q?", "Other Q?"]})


def test_screen_flags_changed_constraints_and_leakage():
    original = "How many BRCA1 carriers had at least 3 tumours?"
    assert "unchanged" in reformulation_study.screen(original, original.lower(), [], [])
    flags = " ".join(
        reformulation_study.screen(original, "How many carriers had 4 tumours, 17?", [], ["17"])
    )
    for expected in ("numbers_changed", "qualifiers_changed", "BRCA1", "leakage"):
        assert expected in flags


def row(item_id, variant, condition, evidence, correct, n=0):
    return {
        "item_id": item_id,
        "paper_id": "P" + item_id,
        "ext_id": f"{item_id}-{variant}-{n}",
        "variant": variant,
        "condition": condition,
        "stage_b_status": evidence,
        "stage_c_status": correct,
        "stage_b_group": f"b{n}",
        "stage_c_group": f"c{n}",
        "included_chunk_ids": "a b",
        "candidate_chunk_ids": "a b",
    }


def test_unresolved_and_missing_leave_pairs_and_are_not_failures():
    rows = []
    for c in reformulation_study.REPRESENTATIONS:
        rows.append(row("1", "original", c, "delivered", "correct"))
        rows.append(row("1", "rewrite", c, "delivered", "correct", 1))
        status = "incorrect" if c == "JATS" else "correct"
        rows.append(row("1", "rewrite", c, "pending_review", status, 2))
        status = "missing" if c == "JATS" else "correct"
        rows.append(row("1", "rewrite", c, "not_delivered", status, 3))
    result = reformulation_study.summarize(rows)
    correct = result["outcomes"]["correct"]
    assert (correct["planned_rewrites"], correct["paired_evaluable_rewrites"]) == (3, 2)
    assert correct["mean_jats_minus_pdf"] == -0.5
    stats = result["per_question"]["1"]["correct"]["JATS"]
    assert stats["pattern"] == "mixed" and stats["pairwise_disagreement"] == 1.0
    assert result["outcomes"]["evidence"]["paired_evaluable_rewrites"] == 2


def test_decisions_apply_only_to_open_rows():
    rows = [row("1", "rewrite", "JATS", "pending_review", "correct", 1)]
    decisions = [{"group": "b1", "status": "delivered"}, {"group": "c1", "status": "incorrect"}]
    reformulation_study.apply_decisions(rows, decisions)
    assert (rows[0]["stage_b_status"], rows[0]["stage_c_status"]) == ("delivered", "correct")


def test_suggestion_needs_every_cited_chunk():
    judged = [("delivered", {"a", "b"}, {"a", "b", "c"})]
    assert reformulation_study.suggest({"a", "b", "z"}, judged)
    assert not reformulation_study.suggest({"a", "z"}, judged)


def test_completed_observations_are_kept_and_only_failures_retried(tmp_path):
    record = {
        "ext_id": "x_1",
        "item_id": "q_1",
        "paper_id": "P001",
        "variant": "rewrite",
        "condition": "JATS",
        "context_sha256": "c",
        "question": "Q?",
    }

    def broken():
        raise RuntimeError("device lost")

    assert not generate_answers.observe("k", record, tmp_path, broken)
    assert generate_answers.pending(["k"], tmp_path) == ["k"]
    assert generate_answers.observe("k", record, tmp_path, lambda: {"raw": "nonsense"})
    stored = json.loads((tmp_path / "results/k.json").read_text())
    assert (stored["status"], stored["parse_status"]) == ("completed", "unparseable")
    assert generate_answers.pending(["k"], tmp_path) == []
    with pytest.raises(FileExistsError):
        reformulation_study.write_new(tmp_path / "results/k.json", "{}")


def test_adjudicable_non_evaluable_scores_get_a_group_and_gold_unusable_does_not(monkeypatch):
    from types import SimpleNamespace as NS

    item = NS(item_id="q_1", answer_class="categorical_conclusion", gold=None)
    monkeypatch.setattr(reformulation_study, "item_digest", lambda i: "d" * 64)
    result = {"status": "completed", "parse_status": "parsed", "abstained": False, "answer": "A b"}

    def verdict(status, reason):
        return lambda *_: NS(status=status, reason=reason, interpreted=("x",))

    monkeypatch.setattr(
        reformulation_study, "score_answer", verdict("non_evaluable", "wording_not_approved")
    )
    status, reason, group = reformulation_study.evaluate_one(item, result)
    assert (status, reason) == ("non_evaluable", "wording_not_approved") and group.startswith("c_")
    again = {**result, "answer": "A  b"}  # same normalized answer: same decision group
    assert reformulation_study.evaluate_one(item, again)[2] == group
    assert reformulation_study.evaluate_one(item, {**result, "answer": "Other"})[2] != group
    monkeypatch.setattr(
        reformulation_study, "score_answer", verdict("non_evaluable", "gold_unusable")
    )
    assert reformulation_study.evaluate_one(item, result)[2] == ""
    monkeypatch.setattr(reformulation_study, "score_answer", verdict("incorrect", "value_mismatch"))
    assert reformulation_study.evaluate_one(item, result)[2] == ""


def test_stage_b_subset_is_nested_keeps_originals_and_ignores_outcomes():
    records = [{"ext_id": "o", "item_id": "q", "variant": "original"}] + [
        {"ext_id": f"r{n}", "item_id": "q", "variant": "rewrite", "stage_c_status": "x"}
        for n in range(30)
    ]
    ten, twenty = (
        reformulation_study.stage_b_subset(records, 10),
        reformulation_study.stage_b_subset(records, 20),
    )
    assert "o" in ten and len(ten) == 11 and ten < twenty and len(twenty) == 21
    assert reformulation_study.stage_b_subset(records[::-1], 10) == ten
    assert len(reformulation_study.stage_b_subset(records, None)) == 31


def test_review_sampling_is_reproducible_and_spreads_over_strata():
    sys.path.insert(0, str(ROOT / "extensions"))
    review_packets = load("review_packets")
    units = [{"item": i % 4, "n": i} for i in range(40)]
    pick = review_packets.stratified(units, lambda u: u["item"], 8)
    assert pick == review_packets.stratified(units[::-1], lambda u: u["item"], 8)
    assert {u["item"] for u in pick} == {0, 1, 2, 3}


def test_import_candidates_order_supplement_and_unused(tmp_path):
    import csv as csv_mod

    base = {
        "scope": "t",
        "base": [
            {
                "item_id": "q1",
                "paper_id": "P1",
                "answer_class": "x",
                "question": "What does BRCA1 repair in 12 cells?",
            }
        ],
    }

    def cand(rounds, texts, parsed):
        return {
            "model": "m",
            "model_manifest_sha256": "h",
            "prompt_sha256": "p",
            "sampling": {},
            "rounds": rounds,
            "questions": {"q1": base["base"][0]["question"]},
            "candidates": {"q1": texts},
            "calls": [
                {"item_id": "q1", "round": r, "parsed": n}
                for r, n in zip(range(rounds[0], rounds[1] + 1), parsed, strict=True)
            ],
        }

    (tmp_path / "base.json").write_text(json.dumps(base))
    (tmp_path / "a.json").write_text(
        json.dumps(
            cand(
                [1, 2],
                [
                    "Which process does BRCA1 repair in 12 cells?",
                    "Which process does BRCA1 repair in 12 cells?",
                    "In 12 cells, what is repaired by BRCA1?",
                    "What does BRCA1 repair in 12 cells?",
                ],
                [2, 2],
            )
        )
    )
    (tmp_path / "b.json").write_text(
        json.dumps(cand([3, 3], ["What is repaired by BRCA1 in 12 cells?"], [1]))
    )
    out = tmp_path / "o"
    reformulation_study.main(
        [
            "import-candidates",
            "--base",
            str(tmp_path / "base.json"),
            "--candidates",
            str(tmp_path / "b.json"),
            str(tmp_path / "a.json"),
            "--out-dir",
            str(out),
        ]
    )
    ledger = list(csv_mod.DictReader((out / "candidate_ledger.csv").read_text().splitlines()))
    assert [r["status"] for r in ledger] == [
        "for_review",
        "auto_excluded",
        "for_review",
        "auto_excluded",
        "for_review",
    ]
    assert [r["round"] for r in ledger] == ["1", "1", "2", "2", "3"]
    packet = list(csv_mod.DictReader((out / "acceptance_packet.csv").read_text().splitlines()))
    assert len(packet) == 3
    for r in packet[:2]:
        r["decision"] = "accept"
    csv_text = io.StringIO()
    w = csv_mod.DictWriter(csv_text, packet[0].keys(), lineterminator="\n")
    w.writeheader()
    w.writerows(packet)
    (tmp_path / "decided.csv").write_text(csv_text.getvalue())
    reformulation_study.main(
        [
            "freeze",
            "--base",
            str(tmp_path / "base.json"),
            "--packet",
            str(tmp_path / "decided.csv"),
            "--per-question",
            "2",
            "--out",
            str(tmp_path / "m.json"),
        ]
    )
    manifest = json.loads((tmp_path / "m.json").read_text())
    assert len(manifest["unused"]) == 1 and len(manifest["wordings"]) == 3


def test_supplementary_round_two_prompts_decisions_and_references(tmp_path, monkeypatch):
    import csv as csv_mod

    question = "What does BRCA1 repair in 12 cells?"
    base = {
        "scope": "t",
        "base": [{"item_id": "q1", "paper_id": "P", "answer_class": "x", "question": question}],
    }
    item_row = {  # a minimal benchmark item; only gold and evidence reach the review packet
        "item_id": "q1",
        "gold": {"answer_class": "x", "value": "DNA breaks"},
        "evidence_sets": [{"components": [{"role": "answer", "text": "DNA breaks"}]}],
    }
    monkeypatch.setattr(
        reformulation_study,
        "BenchmarkItem",
        type("B", (), {"model_validate": staticmethod(lambda r: r)}),
    )
    monkeypatch.setattr(reformulation_study, "item_digest", lambda r: None)
    (tmp_path / "items.jsonl").write_text(json.dumps(item_row))

    def cand(rounds, prompt, texts):
        return {
            "model": "m",
            "model_manifest_sha256": "h",
            "sampling": {},
            "prompt_sha256": prompt * 20,
            "rounds": rounds,
            "questions": {"q1": question},
            "candidates": {"q1": texts},
            "calls": [{"item_id": "q1", "round": rounds[0], "parsed": len(texts)}],
        }

    first = [
        "Which process does BRCA1 repair in 12 cells?",
        "In 12 cells, what is repaired by BRCA1?",
    ]
    second = [
        first[0].upper(),
        "What is repaired by BRCA1 in 12 cells?",
    ]  # first one repeats round 1
    for name, data in (("a", cand([1, 1], "a", first)), ("b", cand([7, 7], "b", second))):
        (tmp_path / f"{name}.json").write_text(json.dumps(data))
    (tmp_path / "base.json").write_text(json.dumps(base))
    common = ["--base", str(tmp_path / "base.json"), "--items", str(tmp_path / "items.jsonl")]
    reformulation_study.main(
        [
            "import-candidates",
            *common,
            "--candidates",
            str(tmp_path / "a.json"),
            "--out-dir",
            str(tmp_path / "o1"),
        ]
    )
    packet = list(
        csv_mod.DictReader((tmp_path / "o1/acceptance_packet.csv").read_text().splitlines())
    )
    assert packet[0]["gold_reference"] == '{"answer_class": "x", "value": "DNA breaks"}'
    assert packet[0]["mse_reference"] == "answer=DNA breaks"
    packet[0]["decision"], packet[1]["decision"], packet[1]["reason"] = "accept", "reject", "drift"
    decided = tmp_path / "decided.csv"
    with open(decided, "w", newline="") as handle:
        writer = csv_mod.DictWriter(handle, packet[0].keys())
        writer.writeheader()
        writer.writerows(packet)
    reformulation_study.main(
        [
            "supplement-base",
            "--base",
            str(tmp_path / "base.json"),
            "--ledger",
            str(tmp_path / "o1/candidate_ledger.csv"),
            "--packet",
            str(decided),
            "--per-question",
            "9",
            "--out-dir",
            str(tmp_path / "s"),
        ]
    )
    job = json.loads((tmp_path / "s/base_s3.json").read_bytes())[
        "base"
    ]  # 9 - 1 accepted = 8 missing
    assert job == [{"item_id": "q1", "question": question, "exclude": first}]
    both = [str(tmp_path / "b.json"), str(tmp_path / "a.json")]
    reformulation_study.main(
        [
            "import-candidates",
            *common,
            "--candidates",
            *both,
            "--decisions",
            str(decided),
            "--out-dir",
            str(tmp_path / "o2"),
        ]
    )
    new = list(csv_mod.DictReader((tmp_path / "o2/acceptance_packet.csv").read_text().splitlines()))
    assert [(r["round"], r["decision"]) for r in new] == [
        ("1", "accept"),
        ("1", "reject"),
        ("7", ""),
    ]
    assert len({r["prompt"] for r in new}) == 2  # the repeated wording was not re-offered
    with pytest.raises(SystemExit, match="carried decisions"):
        reformulation_study.main(
            [
                "import-candidates",
                *common,
                "--candidates",
                str(tmp_path / "b.json"),
                "--decisions",
                str(decided),
                "--out-dir",
                str(tmp_path / "o3"),
            ]
        )
    with pytest.raises(SystemExit, match="no round allocation"):
        reformulation_study.supplement_rounds(14)
    assert (
        "{exclusions}" in generate_answers.SUPPLEMENTARY_PROMPT
        and generate_answers.PROMPTS["r1"] != generate_answers.SUPPLEMENTARY_PROMPT
    )


def test_supp2_needs_instructions_keeps_them_and_honours_explicit_rounds(tmp_path):
    import csv as csv_mod

    base = {
        "scope": "t",
        "base": [
            {
                "item_id": "q1",
                "paper_id": "P",
                "answer_class": "x",
                "question": "What accuracy did RF and NB achieve?",
            }
        ],
    }
    (tmp_path / "base.json").write_text(json.dumps(base))
    for name, head in (("ledger", "item_id,round,candidate"), ("packet", "item_id,decision")):
        rows = "q1,1,Which accuracy did RF and NB reach?" if name == "ledger" else "q1,accept"
        (tmp_path / f"{name}.csv").write_text(f"{head}\n{rows}\n")
    (tmp_path / "i.json").write_text(json.dumps({"q1": "Ask for the value, not a comparison."}))
    (tmp_path / "r.json").write_text(json.dumps({"q1": 8}))
    common = [
        "supplement-base",
        "--base",
        str(tmp_path / "base.json"),
        "--ledger",
        str(tmp_path / "ledger.csv"),
        "--packet",
        str(tmp_path / "packet.csv"),
        "--per-question",
        "20",
        "--prompt-id",
        "supp2",
    ]
    with pytest.raises(SystemExit, match="needs a question-specific instruction"):
        reformulation_study.main([*common, "--out-dir", str(tmp_path / "n")])
    reformulation_study.main(
        [
            *common,
            "--instructions",
            str(tmp_path / "i.json"),
            "--rounds",
            str(tmp_path / "r.json"),
            "--out-dir",
            str(tmp_path / "s"),
        ]
    )
    (record,) = json.loads((tmp_path / "s/base_s8.json").read_bytes())["base"]
    assert record["instruction"] == "Ask for the value, not a comparison."
    assert record["exclude"] == ["Which accuracy did RF and NB reach?"]
    plan = json.loads((tmp_path / "s/supplement_plan.json").read_bytes())
    assert plan["first_round"] == 2 and plan["questions"]["q1"]["rounds"] == 8
    rendered = generate_answers.PROMPTS["supp2"].format(
        count=10, question="Q?", exclusions="- x", instruction="ONLY-HERE"
    )
    assert "ONLY-HERE" in rendered and "- x" in rendered and csv_mod  # every field is filled


def test_production_stage_b_packets_are_masked_nested_exact_and_resumable(tmp_path):
    import csv as csv_mod

    sys.path.insert(0, str(ROOT / "extensions"))
    review_packets = load("review_packets")
    item_row = {
        "item_id": "q1",
        "answer_class": "x",
        "jats_refs": [],
        "pdf_refs": [],
        "gold": {"answer_class": "x", "value": "7"},
        "evidence_sets": [{"components": [{"role": "answer", "text": "7"}]}],
    }
    (tmp_path / "items.jsonl").write_text(json.dumps(item_row))
    records = []
    for i in range(4):  # an original and three rewrites, each with its own context
        for condition in ("JATS", "PDF_DOCLING"):
            text = f"[evidence]\nctx {i}{condition[0]}\n[/evidence]"
            records.append(
                {
                    "ext_id": f"e{i}",
                    "item_id": "q1",
                    "variant": "original" if i == 0 else "rewrite",
                    "condition": condition,
                    "question": f"Exact wording {i}?",
                    "context": text,
                    "context_sha256": reformulation_study.sha256_bytes(text.encode()),
                    "included_chunk_ids": [f"c{i}{condition}"],
                }
            )
    (tmp_path / "contexts.json").write_text(json.dumps({"records": records}))
    common = [
        "stage-b",
        "--contexts",
        str(tmp_path / "contexts.json"),
        "--items",
        str(tmp_path / "items.jsonl"),
    ]

    def run(n, out, *extra):
        import sys as sys_mod

        old, sys_mod.argv = (
            sys_mod.argv,
            ["review_packets.py", *common, "--out-dir", str(out), *extra],
        )
        try:
            review_packets.main()
        finally:
            sys_mod.argv = old
        with open(out / "stage_b_key_unmasked.csv", newline="") as handle:
            return {r["group"] for r in csv_mod.DictReader(handle)}

    one = run(10, tmp_path / "a", "--stage-b-per-question", "10")
    assert len(one) == 8  # all four wordings are inside a 10-per-question subset here
    packet = (tmp_path / "a/stage_b_packets/part_01.md").read_text()
    assert "Exact wording 2?" in packet and "ctx 2" in packet
    assert not {"JATS", "PDF_DOCLING", "original", "rewrite"} & set(packet.split())  # masked
    decided = tmp_path / "decided.csv"
    decided.write_text("group,status\n" + "".join(f"{g},delivered\n" for g in sorted(one)[:3]))
    left = run(10, tmp_path / "b", "--stage-b-per-question", "10", "--decided", str(decided))
    assert left == one - set(sorted(one)[:3])
