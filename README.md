# Evaluating Reproducibility in Retrieval-Augmented Scientific Question Answering for Bioinformatics

Code, configuration, tests and analysis programs for a master's capstone project (MS
Bioinformatics, San José State University). The question: if the same scientific paper is given to
a retrieval-augmented question-answering system in two digital forms, does the system find the same
evidence and give the same answer?

The experiments are finished and their results are frozen. This repository holds the software that
ran and evaluated them. It does not contain the study data or results; see
[Available materials](#available-materials).

## Background

In retrieval-augmented generation (RAG) a language model does not read a whole paper. The paper is
cut into short passages, a search step picks the passages most relevant to the question, and only
those are given to the model, which writes the answer. If the needed passage is missing, the model
may guess, abstain, or answer from what it learned in training.

A publication exists in more than one digital form. Publishers supply structured XML (JATS, used by
PubMed Central), and the same paper is available as a PDF whose text has to be recovered from the
page layout. Tables, numbers, formulas, captions and reading order can come out differently in each
form. The search step and the model see only one form, so the form can change which evidence reaches
the model and therefore the answer.

That makes it a reproducibility issue. If results depend on a choice that is rarely reported, such
as which form of the paper was used, they are hard to repeat or compare across studies. This study
measures the effect of that one choice while holding everything else fixed.

<p align="center"><img src="docs/images/study_overview.png" alt="Flow diagram: the same publication and question are processed in parallel as JATS/XML and as a Docling PDF conversion through ingestion, evidence retrieval and context assembly, and answer generation, then compared on whether sufficient evidence was delivered and whether the answer is correct." width="320"></p>

## Study design

The design is matched: every question is asked about the same paper in both forms, with the same
chunking, search, evidence-token budget, model and settings. Only the document representation differs.

| Element | What was used |
| --- | --- |
| Corpus | 50 bioinformatics papers, each in two matched forms: PubMed Central JATS XML, and the same paper's PDF converted with Docling (`PDF_DOCLING`) |
| Benchmark | 391 questions written from the papers and checked against the original PDF: 86 for development and 305 held back for the final test. Answers fall in five classes: quantitative value, categorical conclusion, molecular or biological entity, bounded entity set, dataset or cohort |
| Passage preparation | Each form is split into passages of up to 384 tokens (a token is a word piece; chunk length is counted with the BGE tokenizer) |
| Search | BM25, a standard keyword-matching ranking method, over the passages of the question's source paper |
| Context given to the model | Whole passages from the top 20 results, as many as fit in a 2,048-token evidence budget counted with the Qwen tokenizer. The maximum budget is the same for both forms; the assembled contexts differ in length |
| Language model | Qwen3-8B, an open-weight model, run with deterministic (greedy) decoding and short structured answers |
| Repeats | Three repeats apply to the confirmatory configuration (each question and form) and the closed-book baseline; repeat 1 was fixed in advance as the primary observation |

Benchmark questions were found from the JATS text, confirmed in the original PDF, reviewed, audited
and frozen before any experimental ingestion. Parser output, retrieval results and model answers
did not decide which questions, gold answers or papers were included.

### Evaluation stages

Each answer is traced back through the chain below and judged at three stages:

```
paper → ingestion → canonical text → passages → search results → context → answer → evaluation
```

- Stage A, evidence preserved: is the evidence needed to answer still present in that form of the paper?
- Stage B, evidence delivered: did that evidence reach the model in the supplied context? This is the first co-primary outcome.
- Stage C, answer correct: is the model's answer correct against the benchmark? This is the second co-primary outcome.

In the confirmatory arm, Stage A found that all 610 question-form combinations (305 questions × 2
forms) preserved at least one sufficient evidence set (502 preserved, 108 altered but still
sufficient). Preservation does not guarantee delivery: the evidence must still fall in an indexed
chunk, rank within the top 20 and fit in the evidence budget, so Stage B failures occur after
Stage A succeeds.

The Stage A, B and C judgments were made by one researcher. AI-generated proposals were used for
some review steps as advisory input only, and the researcher decided every label. Review material
hid the document form where it could, but masking was partial: extraction artifacts can still
reveal the form. Python scoring is authoritative; the statistical analysis, written in R,
reads a validated, hashed table exported by Python. It compares the two forms question by question
using a whole-paper bootstrap (questions from one paper are not independent), cluster-robust
standard errors and Holm adjustment for the two co-primary outcomes.

## Principal findings

### Original confirmatory study

Confirmatory arm: 305 held-out questions from 39 papers, both forms, three repeats (1,830
observations), analysed on paired complete cases at repeat 1.

| Co-primary outcome | JATS | PDF_DOCLING | JATS − PDF_DOCLING, pp (95% paper bootstrap) | Holm-adjusted p |
| --- | ---: | ---: | ---: | ---: |
| Evidence delivered (288 complete pairs) | 81.9% | 93.8% | −11.8 (−17.3, −6.6) | 0.0003 |
| Answer correct (301 complete pairs) | 70.4% | 77.4% | −7.0 (−13.4, −1.0) | 0.036 |

Under this configuration the converted PDF delivered the needed evidence, and led to correct answers,
more often than the JATS text. That is a result for the tested processing pipeline, not a finding that
PDF is a better document format. Decoding was greedy and the three repeats were identical in every
group, so they test computational replay, not stochastic variability.

### Exploratory research extensions

After the confirmatory results were closed, further analyses probed them. They are exploratory
and post hoc: they use the same questions and data, have no multiplicity control and no
confirmatory hypothesis, and do not revise any confirmatory result. Their code is in
[`extensions/`](extensions/) and is described in [docs/EXTENSIONS.md](docs/EXTENSIONS.md).

Not everything here was designed after the results. The closed-book, dense, 192-token and
full-corpus arms were part of the original experimental plan, and their answers were generated
in the same final test; their evaluation was deferred and completed afterwards. The evidence-delivery
review of those arms, the question reformulation, the mechanism analysis and the splitting
intervention were designed after the confirmatory results were known.

| Extension | Principal observation | Main limitation |
| --- | --- | --- |
| Question reformulation (24 questions, 30 meaning-preserving rewrites each) | Paired JATS − PDF_DOCLING differences were −7.9 pp (−20.4, +0.8) for delivery and −3.5 pp (−14.9, +6.8) for correctness: both favor PDF_DOCLING and both intervals include zero | 24 questions, one rewriting model, AI-assisted screening; not evidence of equivalence |
| Repeatability and scorer sensitivity | Identical outputs across the three repeats in every group. A secondary scorer-sensitivity analysis was run alongside; the frozen primary scoring was left unchanged | Same environment only; generated token ids were not retained |
| Evidence-loss mechanism analysis | Of 73 confirmed evidence-delivery failures, 62 were traced to paragraphs over 384 tokens that the whole-unit chunking rule left out of the index (48 JATS, 14 PDF_DOCLING) | Single reviewer; reason codes are not a validated breakdown |
| Deferred arms: answer correctness | Closed-book answers were correct for 13 of 305 questions (4.3%), against 70.4% (JATS) and 77.0% (PDF_DOCLING) open-book (marginal rates). The 192-token configuration lost 36.9 pp (JATS) and 31.7 pp (PDF_DOCLING); dense and full-corpus retrieval stayed within a few points of the confirmatory arm | The arms share questions, papers and model; they are not independent replications |
| Targeted oversized-paragraph splitting | Splitting long paragraphs between sentences raised evidence delivery by 12.8 pp (JATS) and 5.4 pp (PDF_DOCLING) and answer correctness by 11.3 and 5.3 pp. The gap changes use different common question sets. The JATS − PDF_DOCLING delivery gap changes are computed on the 288 questions evaluable for delivery in all four cells: the gap narrowed from −11.8 to −3.5 pp (change +8.3 pp, 95% paper bootstrap 3.3 to 13.8). The correctness gap changes are computed on the 301 questions evaluable for correctness in all four cells: the gap narrowed from −7.0 to −0.7 pp (change +6.3 pp, 1.0 to 11.8) | Retrospective design; see below |
| Alternative retrieval configurations: evidence delivery | See the table below | Different review occasions and guidance versions; unresolved labels fell from 26 to 0, 2 and 11 |

The splitting intervention follows from the mechanism analysis. It was designed after the test-set
failures had been seen, on the same benchmark, so it is a retrospective intervention and not a new
confirmatory test. Ranking and context packing changed along with the paragraphs, and the new evidence judgments
were made by the same single reviewer on a later occasion, so possible rater drift is not reflected
in the intervals. The changes are observed differences, not isolated causal effects.

Changes from the confirmatory retrieval set-up (percentage points), same 305 questions:

| Configuration | Delivery change, JATS / PDF_DOCLING | Correctness change, JATS / PDF_DOCLING | JATS − PDF_DOCLING delivery gap |
| --- | --- | --- | --- |
| 192-token chunks | −45.0 / −44.4 | −36.9 / −31.7 | −12.5 (confirmatory −11.8) |
| Dense BGE retrieval | −3.5 / −5.1 | −2.3 / −1.6 (intervals include 0) | −9.9 |
| Full-corpus retrieval | −2.1 / −3.1 | −0.3 / −0.3 (intervals include 0) | −10.1 |

What can and cannot be concluded:

- The chunk limit had a large effect in this setting. Dense retrieval and full-corpus retrieval
  changed delivery and correctness comparatively little in these tested configurations. This does
  not show that retrieval method or scope is unimportant in general.
- The direction of the confirmatory finding (PDF_DOCLING above JATS) held in all four
  configurations. This is directional consistency across arms that share questions, papers and
  model. It is not equivalence and not equal effect sizes (the intervals for the change in the gap
  include zero, which does not show the gaps are equal). It is not a claim about other chunkers,
  rerankers, embedders, depths, generators, parsers or corpora.
- Under full-corpus retrieval, no observed not-delivered context lacked all chunks from the
  question's designated publication. This does not mean that wrong-paper retrieval caused no
  delivery losses.
- Delivery losses and correctness losses coincided mainly where losses were large. This is
  descriptive and confounded by question difficulty.

## Reproducibility approach

- Every input is chosen by explicit path and SHA-256 hash. Files are written once and re-read
  against their recorded hashes.
- Build manifests link each derived artifact to its inputs and to the code that made it, so an
  answer can be traced back to its exact context, passages and source file.
- Protected evaluation steps refuse to run unless an approval record names the exact source
  revision, protocol, custody exception and data batch (`approvals/`).
- The final analysis is pinned: R 4.6.1, a locked `renv` library, a fixed OpenBLAS kernel and a fixed
  seed. Its primary numeric result is compared byte for byte, so it is tied to that platform.
- The extension analyses read only frozen artifacts and write new files only. Each headline
  analysis has an independent recomputation that imports no project code.

### Historical revisions

The confirmatory results were not produced by the latest commit of this repository. The execution
revisions are:

| Step | Revision |
| --- | --- |
| Generation (Colab L4) | `92af41e840b6667c5bf967a08e7ed61da078640a` |
| Stage A packet and review | `04eb08499f518c51a223019795cc20c19b6d1ca7` |
| Stage B review records | `8c0a8255d85409e717cde0c7757ee68efeb0002c` |
| Stage B ingestion, Stage C queue, first confirmatory evaluation | `71cc332766204c33af785b5b317c93eff3c394a6` |
| Final evaluation run and official R analysis | `cfa2ac026ed8f5e354bd45148774446ce07287cf` |

Commands that verify an official run must be run from the revision that run was approved for. They
will refuse later revisions by design. The extension analyses were produced with earlier
development versions of the scripts now in `extensions/`; see [docs/EXTENSIONS.md](docs/EXTENSIONS.md)
and [docs/REPRODUCING.md](docs/REPRODUCING.md).

## Repository structure

| Path | Contents |
| --- | --- |
| `src/biorag_repro/core` | Hashing, identities, build manifests, write-once file publication |
| `src/biorag_repro/corpus`, `benchmark` | Corpus manifest, benchmark construction and validation |
| `src/biorag_repro/documents` | JATS and PDF ingestion into one canonical document form |
| `src/biorag_repro/retrieval` | Chunking, BM25, dense search, context assembly |
| `src/biorag_repro/generation` | Generator settings, prompts, run and attempt records, environment checks |
| `src/biorag_repro/evaluation` | Stage A, B and C evaluation and the handoff to R |
| `src/biorag_repro/readiness`, `finaltest` | Authorization and custody checks that gate the protected runs |
| `analysis/` | The R statistical analysis, locked with `renv` |
| `extensions/` | The exploratory research extensions: scripts, figure code and independent recomputations |
| `figures/` | R code for the five statistical figures of the confirmatory study |
| `configs/` | Ingestion, environment and per-arm production settings |
| `scripts/` | Command-line programs of the original study |
| `approvals/` | Records that bind protected runs to exact revisions |
| `tests/` | Python tests on synthetic fixtures |
| `docs/` | Reproduction guide, extensions guide, data availability and limitations |

## Installation, tests and entry points

Python 3.11 is required. From a clone:

```bash
python -m pip install -e '.[dev,benchmark,bm25,dense]'
python -m pytest -q -rs
python -m ruff check . && python -m ruff format --check .
```

For a CPU-only build install `torch==2.15.0` from `https://download.pytorch.org/whl/cpu` first.
Tests that need the pinned tokenizer or embedding snapshots (`BIORAG_QWEN_ROOT`,
`BIORAG_BGE_ROOT`), a GPU, or private research records are skipped with a printed reason. The R
tests need R 4.6.1:

```bash
cd analysis
Rscript -e 'renv::restore()'
OPENBLAS_CORETYPE=HASWELL OPENBLAS_NUM_THREADS=1 \
  Rscript -e 'testthat::test_dir("tests/testthat", reporter = "summary", stop_on_failure = TRUE)'
```

The OpenBLAS settings are the kernel the analysis is pinned to. With `stop_on_failure = TRUE` a
failing test makes `Rscript` exit with a non-zero status.

These steps use only synthetic fixtures. Drawing the statistical figures needs the official result
directories and is not part of them (see [figures/README.md](figures/README.md)); the extension
figure programs also need `matplotlib` and `numpy`, which the project extras do not install. The installed console scripts (`biorag-context`,
`biorag-analysis`, `biorag-environment`, `biorag-readiness`), the programs in `scripts/` and the
programs in `extensions/` are listed with their data requirements in
[docs/REPRODUCING.md](docs/REPRODUCING.md) and [docs/EXTENSIONS.md](docs/EXTENSIONS.md).

## Available materials

| Available in this repository | Needs separately released research artifacts |
| --- | --- |
| Source code, configurations, pinned environments, synthetic-fixture tests, the R analysis programs and plotting code | Corpus (JATS and PDF sources, manifests) |
| Documentation of every workflow | Benchmark questions, gold answers and evidence annotations |
| | Generated answers, retrieved contexts, run records |
| | Review and adjudication judgments |
| | Statistical result tables and figures |

The numbers quoted in this README are numerical summaries taken from the author's final reports.
They are not themselves the experimental results: the underlying result artifacts (generated
answers, review judgments, statistical result tables and figures) and the study data are not
distributed, so the summaries cannot be recomputed or checked from this repository.

Decisions on releasing the data artifacts, and under which terms, have not been made, so the
workflows that need them cannot be repeated from this repository alone. No claim is made that the
full study can be reproduced from public material. Model weights are public and pinned by revision.

## Limitations and disclosures

Details are in [docs/DATA_AND_LIMITATIONS.md](docs/DATA_AND_LIMITATIONS.md). In brief: one
open-weight generator, one corpus of 50 papers, two forms of each paper and one PDF converter; a
single reviewer for the human judgments, with AI-assisted advisory proposals; an approved custody
exception because the original external custody requirement could not be established; numerical
results of the final R analysis tied to one platform; and extensions that are exploratory and
post hoc. Observed differences are not isolated causal effects, and directional consistency is not
equivalence.

## License status

No software license has been selected yet, and none is granted by this repository's public
visibility. The code is published for reading, review and checking the study; do not assume
permission to reuse or redistribute it until a license is added. Research-data licensing is a
separate, undecided matter.

## Authorship and citation

Author and maintainer: Rama Krishna Pudota. Cite the software with [CITATION.cff](CITATION.cff).
The manuscript is in preparation, so no paper citation is given yet. Advisor and institutional
acknowledgments will be added with the manuscript.
