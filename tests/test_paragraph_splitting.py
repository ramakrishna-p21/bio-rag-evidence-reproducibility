"""splitting intervention splitting on synthetic scientific examples (character-scaled counter, limit 192)."""

import sys
from pathlib import Path

import pytest
from test_chunking_segments import LONG, S1, S2, S3, S5, S6, jats, paragraph_unit, pdf, scaled
from test_retrieval_models import ref, selection

from biorag_repro.retrieval.chunking import segment_oversized_prose
from biorag_repro.retrieval.models import ConfigurationRef

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "extensions"))
import paragraph_splitting as split

LONG_SENTENCE = "Exposure " + "and outcome " * 20 + "were measured."


def run(doc, limit=192):
    unit, occurrences = paragraph_unit(doc)
    return unit, occurrences, split.split_paragraph(unit, occurrences, scaled, limit)


def bodies(result):
    return [result.body[f.start : f.end] for f in result.fragments]


def test_matches_the_repository_segmenter_when_every_sentence_fits():
    unit, occurrences, result = run(jats(LONG), 400)
    pieces, reason = segment_oversized_prose(unit, occurrences, scaled, 400)
    assert reason is None and not result.residuals
    assert [f.text for f in result.fragments] == [p.context + p.text for p in pieces]
    assert [f.contributors for f in result.fragments] == [p.contributors for p in pieces]


def test_decimals_abbreviations_citations_and_notation_are_not_split():
    _, _, result = run(jats(LONG))
    assert bodies(result) == [s.replace("&lt;", "<") for s in LONG_PARTS]
    assert all(f.tokens <= 192 for f in result.fragments)


LONG_PARTS = [S1, S2, S3, "The estimate was 1.2 × 10<sup>−5</sup> per day (p &lt; 0.001).", S5, S6]


def test_only_the_unfit_sentence_is_excluded_and_no_fragment_spans_it():
    _, _, result = run(jats(f"{S1} {LONG_SENTENCE} {S6}"), 400)
    assert bodies(result) == [S1, S6]
    [residual] = result.residuals
    assert result.body[residual.start : residual.end] == LONG_SENTENCE
    assert residual.reason == split.OVER and residual.tokens > 400


def test_an_occurrence_whose_start_is_excluded_is_only_ever_a_continuation():
    _, _, result = run(jats(f"{LONG_SENTENCE} {S6}"))
    [fragment] = result.fragments
    assert [c.usage for c in fragment.contributors if c.usage.startswith("content")] == [
        "content_continuation"
    ]
    [(_, _, start, end)] = fragment.occurrence_ranges
    assert (start, end) == (len(LONG_SENTENCE) + 1, len(LONG_SENTENCE) + 1 + len(S6))


def test_a_paragraph_without_a_permitted_boundary_is_wholly_residual():
    text = "values were normalised and " * 10 + "reported."
    _, _, result = run(jats(text))
    assert not result.fragments
    assert [r.reason for r in result.residuals] == [split.NO_BOUNDARY]


def test_unlocatable_occurrence_text_leaves_the_paragraph_residual():
    unit, occurrences = paragraph_unit(jats(LONG))
    altered = type(unit)(**{**unit.__dict__, "text": unit.text.replace("Mortality", "Death")})
    result = split.split_paragraph(altered, occurrences, scaled, 192)
    assert not result.fragments and result.residuals[0].reason == split.NOT_LOCATED


def test_only_oversized_supported_paragraphs_are_eligible():
    unit, _ = paragraph_unit(jats(LONG))
    assert split.eligible(unit, scaled, 192)
    assert not split.eligible(unit, scaled, 10_000)
    for change in ({"kind": "caption"}, {"kind": "table_row"}, {"unsupported_reason": "x"}):
        assert not split.eligible(type(unit)(**{**unit.__dict__, **change}), scaled, 192)


def test_partition_check_rejects_omission_and_overlap():
    _, _, result = run(jats(LONG))
    with pytest.raises(ValueError, match="unaccounted"):
        split.check_partition(result.body, result.fragments[:-1], [])
    with pytest.raises(ValueError, match="overlap"):
        split.check_partition(result.body, [result.fragments[0], *result.fragments], [])


def test_pdf_fragments_are_deterministic_and_have_unique_identities():
    plain = LONG.replace("<sup>", "").replace("</sup>", "").replace("&lt;", "<")
    _, _, one = run(pdf(plain))
    _, _, two = run(pdf(plain))
    selected = selection().model_copy(update={"representation": "PDF_DOCLING"})
    cfg = ConfigurationRef(artifact=ref("configuration"), resolved_sha256="a" * 64)
    ids = [split.chunk_id(split.fragment_chunk(f, selected, cfg)) for f in one.fragments]
    assert ids == [split.chunk_id(split.fragment_chunk(f, selected, cfg)) for f in two.fragments]
    assert len(set(ids)) == len(ids) > 1
