"""The private expectations file is read only when present and unchanged since it was pinned."""

import hashlib
import json

import locations as L
import pytest


def _use(monkeypatch, path, pin):
    monkeypatch.setattr(L, "EXPECTATIONS", path)
    monkeypatch.setattr(L, "EXPECTATIONS_SHA256", pin)
    monkeypatch.setattr(L, "_EXPECTATIONS_CACHE", {})


def test_a_missing_file_fails_clearly(tmp_path, monkeypatch):
    _use(monkeypatch, tmp_path / "absent.json", "0" * 64)
    with pytest.raises(SystemExit, match="not found"):
        L.expectations("section")


def test_a_pinned_file_is_read_and_a_changed_one_is_refused(tmp_path, monkeypatch):
    data = json.dumps({"section": {"k": 1}}).encode()
    path = tmp_path / "expectations.json"
    path.write_bytes(data)
    _use(monkeypatch, path, hashlib.sha256(data).hexdigest())
    assert L.expectations("section") == {"k": 1}
    path.write_bytes(data + b" ")
    monkeypatch.setattr(L, "_EXPECTATIONS_CACHE", {})
    with pytest.raises(SystemExit, match="pinned hash"):
        L.expectations("section")
