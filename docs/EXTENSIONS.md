# Research extensions

The confirmatory study (see the [README](../README.md)) evaluated one retrieval configuration. The
programs in [`../extensions/`](../extensions/) carry out later analyses of the same frozen
campaign. All of them are **exploratory and post hoc**: they reuse the confirmatory questions and
data, have no multiplicity control and no confirmatory hypothesis, and do not revise any
confirmatory result. Frozen artifacts are only read; every output goes to a new file that must not
already exist. The one exception is the approved-batch ingestion commands
(`splitting_delivery_ingest.py ingest` and `coordinated`, and `alternative_delivery.py ingest`):
after validating and preserving the approved files they also append one entry to the private
decision ledger (`BIORAG_DECISION_LEDGER`). Appending is the only change they make to an existing
file, and `--dry-run` (where offered) writes nothing.

Nothing here regenerates model answers or changes a judgment unless a section says so. Programs that
generate answers (`generate_answers.py`, the Colab scripts) are listed separately below.

## Data locations

The extensions read and write private research data. No path is built in. Set these environment
variables (defaults are directories beside the current working directory):

| Variable | Meaning | Default |
| --- | --- | --- |
| `BIORAG_EXTENSION_DATA` | Root of the extension results | `extension_data` |
| `BIORAG_ORIGINAL_DATA` | Root of the original study's benchmark and final-test records | `original_data` |
| `BIORAG_ORIGINAL_REPOSITORY` | Checkout holding the ignored `artifacts/` and `models/` of the original study | this repository |
| `BIORAG_PILOT_ROOT` | Development pilot artifacts read by the oversized-unit census | `pilot_data` |
| `BIORAG_DECISION_LEDGER` | Private file that the approved-batch ingestion commands append to | `DECISIONS.md` |
| `BIORAG_PRIVATE_EXPECTATIONS` | Private file of case-specific expectations of the retained records (identities, recorded approval details, historical reviewer-package text). It is not in this repository; its hash is pinned in `locations.py` and programs refuse a file that does not match | `<BIORAG_EXTENSION_DATA>/private_expectations.json` |
| `BIORAG_RANK_BM25_WHEEL` | Pinned `rank_bm25` wheel packaged for the Colab runs | `wheels/rank_bm25-0.2.2-py3-none-any.whl` |

`locations.py` defines them. The names of the result sub-directories inside
`BIORAG_EXTENSION_DATA` are the names under which the retained artifacts were written; they are
kept so those artifacts can be read as they are.

Figure programs use the system `python3` with `matplotlib` and `numpy` only, as they did when the
figures were drawn. The project extras do not install them and `pyproject.toml` does not pin their
versions, so install both before running a figure program (for example `python3 -m pip install
matplotlib numpy`). Run the programs from the repository root, as in the examples below. Independent recomputations (`*_verify*.py`) import no project module.

## Programs by question

Run any program from the repository root with `--help` for its arguments, for example
`python extensions/deferred_correctness.py --help`. Names such as `<name>`, `DIR`, `ZIP`, `F` or `H`
in usage lines are placeholders for your own paths and hashes, not files in this repository. Every
program needs the private data above except the tests, which use synthetic fixtures
(`python -m pytest tests/test_<name>.py`) and need only the installation in the README.

### Question reformulation

How stable are evidence delivery and correctness when a question is reworded, and does the JATS
versus PDF_DOCLING contrast persist?

| Program | Purpose |
| --- | --- |
| `reformulation_study.py` | Question selection, reformulation freezing, retrieval, scoring and summaries |
| `generate_answers.py` | Answer generation with the frozen Qwen3-8B settings (GPU) |
| `review_packets.py` | Masked researcher review packets and review-time extrapolation |
| `reformulation_integration.py` | Strict integration of approved decisions, validation, summaries, unresolved-evidence bounds |
| `reformulation_bounds.py` | Unresolved-evidence bounds, scorer-audit packets, descriptive summaries |
| `reformulation_figures.py` | Figures from the validated result files |
| `colab_reformulation_answers.sh`, `build_reformulation_package.sh` | Colab L4 generation package and runner |

### Repeatability, scorer sensitivity and original-campaign diagnostics

| Program | Purpose |
| --- | --- |
| `original_campaign_diagnostics.py` | Leave-one-publication-out influence, same-environment repeatability, adjudication requirement |
| `scorer_audit_sensitivity.py` | Secondary semantic-scoring sensitivity analysis; the frozen primary scoring is never changed |
| `audit_amendment_sensitivity.py` | Applies an approved audit amendment (`--amendment` JSON) and a targeted item-exclusion sensitivity |
| `item_exclusion_sensitivity.R` | The item-exclusion sensitivity with the project's frozen R estimator |
| `diagnostics_figures.py`, `scorer_audit_amended_figures.py` | Figures |

### Evidence-loss mechanism

Why was needed evidence not delivered?

| Program | Purpose |
| --- | --- |
| `oversized_unit_census.py` | Census of structural units excluded by the whole-unit 384-token rule; context-budget use |
| `evidence_loss_trace.py` | Structural trace of each confirmed delivery failure and masked review packages |
| `evidence_loss_review_supplement.py` | Full-text, masked reviewer supplement |
| `evidence_loss_analysis.py` | Validates approved mechanism decisions, then joins and describes them |
| `evidence_loss_figures.py` | Figures |

### Deferred arms: answer correctness

Closed-book, dense, 192-token and full-corpus arms.

| Program | Purpose |
| --- | --- |
| `deferred_arms.py` | Prepares the sealed batch for evaluation under the frozen scoring |
| `deferred_correctness_prepare.py` | Read-back of the batch, review packets, reuse of earlier judgments |
| `deferred_correctness.py` | Validates approved decisions, checks them against history, integrates and analyses |
| `deferred_correctness_verify.py` | Independent recomputation of every estimate |
| `deferred_correctness_figures.py` | Figures |

### Targeted oversized-paragraph splitting

| Program | Purpose |
| --- | --- |
| `paragraph_splitting.py` | The sentence-aware splitting transform (frozen before any output was built) |
| `splitting_intervention.py` | Builds chunks, indexes, rankings and contexts; reuse inventory; review packets |
| `splitting_delivery_ingest.py` | Validates researcher-approved review batches with the official rules and ingests them |
| `splitting_delivery.py` | Integration and analysis of evidence delivery |
| `splitting_delivery_verify.py`, `splitting_delivery_verify_diagnostics.py` | Independent recomputations |
| `splitting_delivery_figures.py` | Figures |
| `splitting_answers.py`, `colab_splitting_answers.sh` | Answer-generation package, input checks and control gate (Colab L4) |
| `splitting_correctness.py` | Scoring and analysis of answer correctness |
| `splitting_correctness_verify.py`, `splitting_correctness_figures.py` | Independent recomputation and figures |

### Alternative retrieval configurations: evidence delivery

192-token, dense and full-corpus configurations.

| Program | Purpose |
| --- | --- |
| `alternative_delivery.py` | Review workload, reuse of earlier judgments, masked batches, ingestion |
| `alternative_delivery_analysis.py` | The common delivery analysis of one configuration (`--arm`) |
| `alternative_delivery_verify.py` | Independent recomputation |
| `alternative_delivery_figures.py` | Figures for one configuration |
| `alternative_configurations.py` | Side-by-side source tables of all four configurations, read back from the frozen statistics |
| `alternative_configurations_figures.py` | Comparison figures |

## Provenance of the published numbers

The extension results were produced with earlier development versions of these programs, kept under
different file names. When the programs were consolidated, names, paths and lint were changed but
no algorithm, parameter or estimand was. Computations that read only frozen inputs were rerun from
the consolidated programs into new directories and compared with the retained results; the
outcome is stated in [REPRODUCING.md](REPRODUCING.md#consolidation-checks).
