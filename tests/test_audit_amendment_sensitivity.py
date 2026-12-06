import json
import zipfile

import audit_amendment_sensitivity as c
import pytest
import reformulation_study


@pytest.fixture(autouse=True)
def synthetic_amendment(tmp_path):
    path = tmp_path / "amendment.json"
    path.write_text(
        json.dumps(
            {
                "TARGET": "S-target",
                "NOTES": "S-notes",
                "TWINS": ["S-twin"],
                "APPROVED_SHA": "0" * 64,
                "NOTE_TARGET": "synthetic replacement note for the target packet",
                "NOTE_NOTES": "synthetic replacement note for the notes-only packet",
            }
        )
    )
    c.load_amendment(path)


def decisions():
    base = [
        (c.TARGET, "scientific_error"),
        (c.NOTES, "ambiguous_or_cannot_decide"),
        ("S-other", "scientific_error"),
    ]
    return [
        {"packet_id": p, "n_observations": "1", "researcher_classification": k, "notes": "old"}
        for p, k in base
    ]


def test_amendment_changes_only_the_two_approved_rows():
    before = decisions()
    after = c.amended_decisions(before)
    assert before == decisions()  # input untouched
    assert after[0]["researcher_classification"] == "format_or_scorer_limitation"
    assert after[1]["researcher_classification"] == "ambiguous_or_cannot_decide"
    assert after[1]["notes"] == c.NOTE_NOTES
    assert "B0932" not in after[1]["notes"]
    assert after[2] == before[2]


def test_amendment_refuses_unexpected_starting_state():
    with pytest.raises(ValueError):
        c.amended_decisions(c.amended_decisions(decisions()))


def test_reclassify_leaves_the_correct_sample_alone():
    integ = [
        {"packet_id": c.TARGET, "audit_set": k, "audit_classification": "x"}
        for k in ("incorrect", "correct")
    ]
    out = c.reclassify(integ, c.amended_decisions(decisions()))
    assert [r["audit_classification"] for r in out] == ["format_or_scorer_limitation", "x"]


@pytest.mark.parametrize("name", ["../x", "/x", "a/../../x"])
def test_unsafe_archive_names_rejected(tmp_path, name):
    with zipfile.ZipFile(tmp_path / "a.zip", "w") as z:
        z.writestr(zipfile.ZipInfo(name), "x")
    with zipfile.ZipFile(tmp_path / "a.zip") as z:
        assert not c.safe_members(z)


def synthetic():
    rows = []
    for q in range(4):
        for variant, n in (("original", 1), ("rewrite", 5)):
            for i in range(n):
                for rep in c.REPS:
                    ok = (q + i + (rep == "JATS")) % 3 != 0
                    rows.append(
                        {
                            "item_id": f"q{q}",
                            "paper_id": f"P{q}",
                            "ext_id": f"{q}-{variant}-{i}",
                            "variant": variant,
                            "condition": rep,
                            "stage_b_status": "delivered",
                            "stage_c_status": "correct" if ok else "incorrect",
                            "candidate_chunk_ids": "a",
                            "included_chunk_ids": "a",
                        }
                    )
    return rows


def test_independent_correctness_matches_pipeline_and_exclusion_removes_a_whole_question():
    rows = synthetic()
    for sel in (rows, [r for r in rows if r["item_id"] != "q0"]):
        ind, s = (
            c.independent_correct(sel),
            reformulation_study.summarize(sel)["outcomes"]["correct"],
        )
        assert (
            ind["questions"] == len({r["item_id"] for r in sel}) == s["contributing_base_questions"]
        )
        assert ind["difference"] == pytest.approx(s["mean_jats_minus_pdf"])
        assert ind["difference_ci"] == pytest.approx(s["bootstrap_95"])
