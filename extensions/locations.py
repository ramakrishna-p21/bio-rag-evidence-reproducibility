"""Locations of the private research data read and written by the extension scripts.

Nothing here is machine specific. Each root is taken from an environment variable and otherwise
from a directory beside the current working directory. The result-directory names below are the
on-disk names under which the retained private artifacts were written; they are kept unchanged so
that those artifacts can be read as they are.
"""

import hashlib
import json
import os
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]
EXTENSION_DATA = Path(os.environ.get("BIORAG_EXTENSION_DATA", "extension_data"))
ORIGINAL_DATA = Path(os.environ.get("BIORAG_ORIGINAL_DATA", "original_data"))
ORIGINAL_REPOSITORY = Path(os.environ.get("BIORAG_ORIGINAL_REPOSITORY", REPOSITORY))
PILOT_ROOT = Path(os.environ.get("BIORAG_PILOT_ROOT", "pilot_data"))
FINAL_TEST = ORIGINAL_DATA / "evaluation/final_test"

# result directories inside EXTENSION_DATA (historical on-disk names)
DEFERRED_BATCH = "pass4"
REFORMULATION_REVIEW = "pass9"
REFORMULATION = "pass10"
SENSITIVITY = "pass11"
DIAGNOSTICS = "pass12"
MECHANISM = "pass13"
DEFERRED = "pass14"
SPLITTING = "pass15"

# private decision ledger that the approved-batch ingestion commands append to
DECISION_LEDGER = Path(os.environ.get("BIORAG_DECISION_LEDGER", "DECISIONS.md"))
RANK_BM25_WHEEL = Path(
    os.environ.get("BIORAG_RANK_BM25_WHEEL", "wheels/rank_bm25-0.2.2-py3-none-any.whl")
)

# Case-specific expectations of the retained private records (identities, expected statuses, recorded
# approval details). They are private research records, never part of the repository: this file is
# read from the extension data, checked against a pinned hash, and absent from a public checkout.
EXPECTATIONS = Path(
    os.environ.get("BIORAG_PRIVATE_EXPECTATIONS", EXTENSION_DATA / "private_expectations.json")
)
EXPECTATIONS_SHA256 = "a5c7ec4aa0d9923df2c40809664590e848a7740f2f1ba01b96608cfd84b4d74f"
_EXPECTATIONS_CACHE: dict = {}


def expectations(section: str):
    """One section of the private expectations file, after checking the file against its pin."""
    if not _EXPECTATIONS_CACHE:
        if not EXPECTATIONS.is_file():
            raise SystemExit(
                f"private expectations file not found: {EXPECTATIONS} (set BIORAG_PRIVATE_EXPECTATIONS)"
            )
        data = EXPECTATIONS.read_bytes()
        if hashlib.sha256(data).hexdigest() != EXPECTATIONS_SHA256:
            raise SystemExit(
                f"private expectations file {EXPECTATIONS} does not match its pinned hash"
            )
        _EXPECTATIONS_CACHE.update(json.loads(data))
    return _EXPECTATIONS_CACHE[section]
