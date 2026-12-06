"""Intervention transform: sentence-aware splitting of oversized paragraphs.

Frozen together with the design specification before any intervention output is built.

Sentence boundaries are exactly those of the repository's opt-in segmenter
(`chunking._sentence_cuts`, 2026-11-11). Two deliberate differences from that candidate:
only `paragraph` units are processed, and a sentence that cannot fit is left out on its own
(the candidate leaves the whole unit excluded). Original chunks are never rebuilt or repacked:
fragments of one paragraph are packed only with each other.
"""

from dataclasses import dataclass

from biorag_repro.retrieval.chunking import (
    Counter,
    RenderedUnit,
    _occurrence_spans,
    _sentence_cuts,
    discover_occurrences,
    render_units,
)
from biorag_repro.retrieval.models import (
    CanonicalInput,
    Chunk,
    ConfigurationRef,
    SourceContributor,
    SourceOccurrence,
)
from biorag_repro.retrieval.storage import record_ref

LIMIT = 384
KIND = "paragraph"
OVER = "single_sentence_over_limit"
NO_BOUNDARY = "no_permitted_sentence_boundary"
NOT_LOCATED = "occurrence_text_not_located"


@dataclass(frozen=True)
class Fragment:
    start: int  # offsets in the unit body (rendered unit text without its qualification line)
    end: int
    text: str  # complete chunk text: section context + qualification line + body[start:end]
    tokens: int
    contributors: list[SourceContributor]
    occurrence_ranges: list[tuple[str, str, int, int]]  # id, usage, start, end in occurrence.text


@dataclass(frozen=True)
class Residual:
    start: int
    end: int
    tokens: int  # of the sentence with its context and qualification line
    reason: str


@dataclass(frozen=True)
class Split:
    unit_id: str
    prefix: str
    body: str
    original_tokens: int
    sentences: int
    fragments: list[Fragment]
    residuals: list[Residual]
    spans: list[tuple[SourceContributor, int, int]]  # empty when occurrences were not located


def eligible(unit: RenderedUnit, count: Counter, limit: int = LIMIT) -> bool:
    return (
        unit.kind == KIND
        and unit.unsupported_reason is None
        and count(unit.context + unit.text) > limit
    )


def split_paragraph(
    unit: RenderedUnit,
    occurrences: dict[str, SourceOccurrence],
    count: Counter,
    limit: int = LIMIT,
) -> Split:
    prefix = ""
    if unit.text.startswith("[qualification "):
        prefix = unit.text[: unit.text.index("\n") + 1]
    body = unit.text[len(prefix) :]
    original = count(unit.context + unit.text)

    def tokens(start: int, end: int) -> int:
        return count(unit.context + prefix + body[start:end])

    def result(sentences, fragments, residuals, spans):
        return Split(unit.unit_id, prefix, body, original, sentences, fragments, residuals, spans)

    spans = _occurrence_spans(unit, occurrences, body)
    if spans is None:
        return result(0, [], [Residual(0, len(body), original, NOT_LOCATED)], [])
    cuts = _sentence_cuts(body, [(s, e) for _, s, e in spans])
    edges = [0] + [p for cut in cuts for p in cut] + [len(body)]
    sentences = list(zip(edges[::2], edges[1::2], strict=True))

    groups: list[tuple[int, int]] = []
    residuals: list[Residual] = []
    extendable = False  # a group never reaches across an excluded sentence
    for start, end in sentences:
        size = tokens(start, end)
        if size > limit:
            residuals.append(Residual(start, end, size, OVER if cuts else NO_BOUNDARY))
            extendable = False
        elif extendable and tokens(groups[-1][0], end) <= limit:
            groups[-1] = (groups[-1][0], end)
        else:
            groups.append((start, end))
            extendable = True

    # Which fragments each content occurrence reaches; a zero-length one stays where it falls.
    reach: dict[int, list[tuple[int, int]]] = {}
    first_character: dict[int, int] = {}
    for link, s, e in spans:
        if e > s:
            text = occurrences[link.occurrence_id].text or ""
            reach[id(link)] = [g for g in groups if s < g[1] and e > g[0]]
            first_character[id(link)] = s + len(text) - len(text.lstrip())
        elif groups and not any(r.start <= s < r.end for r in residuals):
            reach[id(link)] = [next(g for g in groups if s < g[1] or g == groups[-1])]
            first_character[id(link)] = -1
        else:
            reach[id(link)] = []
    located = {id(link): (s, e) for link, s, e in spans}

    fragments = []
    for group in groups:
        start, end = group
        links, ranges = [], []
        for link in unit.contributors:
            if link.usage != "content":
                links.append(link)
                continue
            if group not in reach[id(link)]:
                continue
            first = first_character[id(link)]
            # `content` only where the occurrence begins; elsewhere it is never the whole source.
            usage = "content" if first == -1 or start <= first < end else "content_continuation"
            links.append(link.model_copy(update={"usage": usage}))
            s, e = located[id(link)]
            ranges.append((link.occurrence_id, usage, max(start, s) - s, max(min(end, e) - s, 0)))
        text = unit.context + prefix + body[start:end]
        fragments.append(Fragment(start, end, text, tokens(start, end), links, ranges))

    check_partition(body, fragments, residuals)
    return result(len(sentences), fragments, residuals, spans)


def check_partition(body: str, fragments, residuals) -> None:
    """Fragments and residual sentences, in order, plus whitespace, are exactly the body."""
    cursor = 0
    for part in sorted([*fragments, *residuals], key=lambda p: p.start):
        if part.start < cursor or body[cursor : part.start].strip():
            raise ValueError("fragments overlap or lose source text")
        cursor = part.end
    if body[cursor:].strip():
        raise ValueError("trailing source text is unaccounted")


def split_document(document, selected: CanonicalInput, algorithm: str, count: Counter):
    """Every eligible paragraph of one canonical document, in source order."""
    occurrences = discover_occurrences(document, selected.canonical)
    by_id = {o.occurrence_id: o for o in occurrences}
    units = render_units(document, occurrences, algorithm)
    return [(u, split_paragraph(u, by_id, count)) for u in units if eligible(u, count)], occurrences


def fragment_chunk(fragment: Fragment, selected: CanonicalInput, cfg: ConfigurationRef) -> Chunk:
    seen, links = set(), []
    for link in fragment.contributors:
        key = (link.occurrence_id, link.node_id, link.usage)
        if key not in seen:
            seen.add(key)
            links.append(link)
    return Chunk(
        input=selected,
        configuration=cfg,
        contributors=links,
        rendered_text=fragment.text,
        construction_tokens=fragment.tokens,
    )


def chunk_id(chunk: Chunk) -> str:
    return record_ref(chunk).artifact_id
