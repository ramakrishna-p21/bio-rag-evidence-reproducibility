"""Review-material helpers on synthetic entries. The official validator has its own tests."""

import hashlib
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "extensions"))

import alternative_delivery as delivery
import alternative_delivery_verify as verify
import pytest


def test_handles_are_consecutive_across_configurations():
    first, second, third = delivery.WORKLOAD
    assert delivery.first_number(first) == 1
    assert delivery.first_number(second) == 1 + delivery.WORKLOAD[first][1]
    assert delivery.first_number(third) + delivery.WORKLOAD[third][1] - 1 == sum(
        new for _, new in delivery.WORKLOAD.values()
    )


def test_batches_cover_everything_once_within_the_limit():
    batches = delivery.split_batches(list(range(123)))
    assert [len(b) for b in batches] == [50, 50, 23]
    assert [x for b in batches for x in b] == list(range(123))


def entry():
    return {
        "handle": "E0001",
        "evidence_sets": [[{}, {}], [{}]],
        "chunks": [
            {"chunk": "C1", "designated_paper": False, "text": "other"},
            {"chunk": "C2", "designated_paper": True, "text": "own paper text"},
        ],
    }


@pytest.mark.parametrize("status", ["delivered", "not_delivered", "unresolved"])
def test_probe_records_keep_the_template_fields(status):
    record = delivery.probe(entry(), status)
    assert set(record) == set(delivery.blank("E0001"))
    assert {c["chunk"] for c in record["citations"]} <= {"C2"}
    if status == "delivered":
        assert [c["component_index"] for c in record["citations"]] == [0, 1]
    if status == "not_delivered":
        assert [m["set_index"] for m in record["missing_components"]] == [0, 1]


def test_masking_pattern():
    for text in (
        "chunk_robustness",
        "dense_robustness",
        "PDF_DOCLING",
        "obs_" + "a" * 20,
        "q_" + "0" * 32,
        "matrix_arm",
    ):
        assert delivery.LEAKS.search(text)
    assert not delivery.LEAKS.search("the model was robust in dense tissue after BM25 ranking")


def record(status, **changes):
    base = delivery.probe(entry(), status)
    return {**base, **changes}


@pytest.mark.parametrize("status", ["delivered", "not_delivered", "unresolved"])
def test_well_formed_records_have_no_format_problem(status):
    assert delivery.format_problems(record(status)) == []


@pytest.mark.parametrize(
    "status, changes",
    [
        ("delivered", {"reason": "absent_in_context"}),
        ("delivered", {"flags": ["conflicting_context"]}),
        ("not_delivered", {"reason": "not_ranked"}),
        ("not_delivered", {"missing_components": []}),
        ("not_delivered", {"missing_components": [{"set_index": 0, "component_index": 0, "x": 1}]}),
        ("unresolved", {"unresolved_reason": " "}),
        ("unresolved", {"rationale": None}),
    ],
)
def test_format_problems_are_found(status, changes):
    assert delivery.format_problems(record(status, **changes))


@pytest.mark.parametrize(
    "chunk, quote, occurrence, ok",
    [
        ("C2", "own", None, True),
        ("C2", "p", None, False),
        ("C2", "e", None, False),
        ("C2", "e", 2, True),
        ("C2", "e", 3, False),
        ("C2", "absent", None, False),
        ("C1", "other", None, False),
        ("C9", "own", None, False),
    ],
)
def test_quotes_need_a_designated_chunk_and_an_unambiguous_occurrence(chunk, quote, occurrence, ok):
    citation = {"set_index": 0, "component_index": 0, "chunk": chunk, "quote": quote}
    if occurrence:
        citation["occurrence"] = occurrence
    value = {"citations": [citation], "conflict_citations": []}
    assert (delivery.quote_problems(value, entry()) == []) is ok


def test_components_cited_and_missing_are_listed():
    value = record("not_delivered")
    value["citations"] = [{"set_index": 0, "component_index": 0, "chunk": "C2", "quote": "own"}]
    assert delivery.cited_and_missing(value) == [(0, 0)]


def test_correction_replaces_exactly_once_and_refuses_anything_else():
    assert delivery.corrected("a b c", [{"old": "b", "new": "x y"}]) == "a x y c"
    for text in ("a c", "b b"):
        with pytest.raises(SystemExit):
            delivery.corrected(text, [{"old": "b", "new": "x"}])


def test_listed_reasons_reads_a_wrapped_list():
    text = "with one reason: absent_in_context | partial_components |\n  ambiguous_referent. A set"
    assert delivery.listed_reasons(text) == [
        {"absent_in_context", "partial_components", "ambiguous_referent"}
    ]


def packet(tmp_path, **changes):
    guidance = b"rubric"
    queue = [{"handle": "E0001"}]
    batch = {
        "RUBRIC.md": guidance,
        "cases.md": b"# t\n\n## E0001\n",
        "queue.json": json.dumps(queue).encode(),
        "decisions_template.json": json.dumps([delivery.blank("E0001")]).encode(),
    } | changes
    packages = {
        "reviewer_guidance": {"GUIDANCE.md": guidance, "SESSION_INSTRUCTIONS.md": b"read"},
        "review_batch_01": batch,
    }
    for name, files in packages.items():
        listed = "".join(f"{hashlib.sha256(v).hexdigest()}  {f}\n" for f, v in files.items())
        with zipfile.ZipFile(tmp_path / f"{name}.zip", "w") as archive:
            for f, v in (files | {"MANIFEST.sha256": listed.encode()}).items():
                archive.writestr(f"{name}/{f}", v)
    receipt = {
        "guidance_sha256": hashlib.sha256(guidance).hexdigest(),
        "entries": 1,
        "batches": [1],
    }
    delivery.read_back(
        tmp_path, receipt, {"E0001": {}}, delivery.deferred_correctness_prepare.Checks()
    )


def test_exported_packets_pass_read_back(tmp_path):
    packet(tmp_path)


@pytest.mark.parametrize(
    "changes",
    [
        {"RUBRIC.md": b"other"},
        {"cases.md": b"## E0001\nPDF_DOCLING"},
        {"cases.md": b"## E0002\n"},
        {"decisions_template.json": b"[]"},
        {"mapping.csv": b"x"},
    ],
)
def test_exported_packet_defects_are_found(tmp_path, changes):
    with pytest.raises(SystemExit):
        packet(tmp_path, **changes)


def test_a_contact_domain_in_supplied_text_is_context_and_nothing_else_is_excused():
    source = "E-mail: someone@gmail.test"
    assert delivery.masking_leaks(f"## E0001\n{source}", [source]) == []
    assert delivery.masking_leaks(f"{source} other@gmail.test", [source]) == ["@gmail"]
    assert delivery.masking_leaks(source) == ["@gmail"]
    assert delivery.masking_leaks("PDF_DOCLING", ["PDF_DOCLING"]) == ["PDF_DOCLING"]


def test_archive_names_and_current_files_follow_the_revisions():
    plain = delivery.archive_names(["batch_01"], {})
    assert plain["batch_01", "approved"] == "review_consolidated/review_batch_01_approved.json"
    assert len(plain) == 2
    instruction = {"archive_prefix": "", "batch_notes": True, "revisions": {"batch_01": {}}}
    names = delivery.archive_names(["batch_01", "batch_02"], instruction)
    assert len(names) == 5 + 3
    assert names["batch_01", "approved_revised"] == "review_batch_01_approved_revised.json"
    assert ("batch_02", "approved_revised") not in names
    assert delivery.current_kinds("batch_01", instruction) == (
        "proposed_revised",
        "approved_revised",
    )
    assert delivery.current_kinds("batch_02", instruction) == ("proposed_original", "approved")


def test_changed_records_ignore_only_the_approval_time():
    before = [{"handle": "E1", "status": "a", "at_utc": None}, {"handle": "E2", "status": "a"}]
    after = [{"handle": "E1", "status": "a", "at_utc": "t"}, {"handle": "E2", "status": "b"}]
    assert delivery.changed_records(before, after) == {"E2": ["status"]}
    with pytest.raises(SystemExit):
        delivery.changed_records(before, after[::-1])


def test_cited_digests_are_whole_sha256_values_only():
    digest = "ab" * 32
    assert delivery.cited_digests(f"SHA `{digest}` and {digest}0 and {'c' * 40}") == {digest}


def test_independent_selection_prefers_the_revised_approval(tmp_path):
    for folder, status in (("approved", "not_delivered"), ("approved_revised", "delivered")):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "b.json").write_text(json.dumps([{"handle": "E1", "status": status}]))
    assert verify.current_decisions(tmp_path) == {"E1": "delivered"}


def test_designated_flags_are_checked_against_chunk_identity():
    papers = {"a": "P_other", "b": "P_own"}
    assert delivery.designated_mismatches(entry(), ["a", "b"], "P_own", papers) == []
    assert delivery.designated_mismatches(entry(), ["b", "a"], "P_own", papers) == ["C1", "C2"]
    assert delivery.designated_mismatches(entry(), ["a"], "P_own", papers) == ["chunk handles"]
    assert delivery.composition(["a", "b", "b"], "P_own", papers) == (3, 2)


def test_other_paper_text_cannot_stand_in_for_the_designated_publication():
    probes = delivery.other_paper_probes(entry())
    assert len(probes) == 2
    assert all(delivery.quote_problems(p, entry()) for p in probes)
    own = entry()
    own["chunks"] = own["chunks"][1:]
    assert delivery.other_paper_probes(own) == []


def test_historical_labels_are_never_chosen_between():
    source = {"status": "unresolved", "reason": None}
    assert delivery.historical_label([source, source]) == ("unresolved", "")
    for sources in ([], [source, {"status": "delivered", "reason": None}]):
        with pytest.raises(SystemExit):
            delivery.historical_label(sources)


def test_coverage_is_exactly_once():
    assert delivery.covers_once(["a", "b", "c"], ["c"], ["a", "b"])
    for parts in ((["a"], ["b"]), (["a", "b"], ["b", "c"]), (["a", "b", "c"], ["d"])):
        assert not delivery.covers_once(["a", "b", "c"], *parts)


def planned():
    rows = [
        {
            "observation_key": "new",
            "handle": "E1",
            "context_identical_to_confirmatory": False,
            "confirmatory_delivery_status": "delivered",
        },
        {
            "observation_key": "old",
            "handle": "",
            "context_identical_to_confirmatory": True,
            "confirmatory_delivery_status": "unresolved",
        },
    ]
    judged = {"E1": {"status": "not_delivered", "reason": "absent_in_context"}}
    reused = {
        "old": {
            "historical_status": "unresolved",
            "historical_reason": "",
            "historical_basis": "reused_identical_content",
        }
    }
    return rows, judged, reused


def test_integration_labels_each_observation_once_with_its_provenance():
    rows, judged, reused = planned()
    delivery.integrate_labels(rows, judged, reused)
    assert [(r["delivery_status"], r["delivery_basis"]) for r in rows] == [
        ("not_delivered", delivery.NEW),
        ("unresolved", "reused_identical_content"),
    ]


@pytest.mark.parametrize(
    "spoil",
    [
        lambda rows, judged, reused: judged.clear(),
        lambda rows, judged, reused: judged.update(E2=judged["E1"]),
        lambda rows, judged, reused: reused.clear(),
        lambda rows, judged, reused: reused.update(new=reused["old"]),
        lambda rows, judged, reused: rows.append(dict(rows[0])),
        lambda rows, judged, reused: reused["old"].update(historical_status="delivered"),
        lambda rows, judged, reused: rows[1].update(context_identical_to_confirmatory=False),
    ],
)
def test_integration_refuses_gaps_duplicates_and_altered_history(spoil):
    values = planned()
    spoil(*values)
    with pytest.raises(SystemExit):
        delivery.integrate_labels(*values)


def test_retrieval_provenance_counts_by_document_and_traces_each_label():
    rows = [
        {
            "item_id": "i",
            "representation": rep,
            "paper_id": "P_own",
            "observation_key": key,
            "handle": handle,
            "delivery_status": status,
        }
        for rep, key, handle, status in (
            ("JATS", "new", "E1", "delivered"),
            ("PDF_DOCLING", "old", "", "unresolved"),
        )
    ]
    included = {("i", "JATS"): ["own", "other"], ("i", "PDF_DOCLING"): ["other"]}
    papers = {"own": "P_own", "other": "P_other"}
    reused = {"old": {"source_judgments": "[record]"}}
    assert delivery.add_retrieval_provenance(rows, included, papers, reused) == ["old"]
    assert [
        (r["included_chunks"], r["designated_paper_chunks"], r["delivery_source"]) for r in rows
    ] == [(2, 1, "E1"), (1, 0, "[record]")]


def test_validation_reports_are_listed_but_are_not_judgment_files():
    instruction = {"archive_prefix": "", "validation_reports": True, "revisions": {"batch_01": {}}}
    names = delivery.archive_names(["batch_01", "batch_02"], instruction)
    assert names["batch_01", "validation_revised"] == "review_batch_01_validation_revised.md"
    assert names["batch_02", "validation"] == "review_batch_02_validation.md"
    assert ("batch_02", "validation_revised") not in names
    assert {k for _, k in names if k.startswith("validation")} - set(delivery.FILE_KINDS) == {
        "validation",
        "validation_revised",
    }
