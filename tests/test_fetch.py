# Copyright 2026 Prithvi Rana
# SPDX-License-Identifier: Apache-2.0
import json

import pytest
from huggingface_hub.errors import LocalEntryNotFoundError

import boltroute.fetch as fetch
from boltroute.fetch import ModelCodeError, code_override, is_cached, is_complete, resolve, split_revision


def make_model(path, config=None, shards=("model.safetensors",), index=False):
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps(config or {"model_type": "qwen2"}))
    for s in shards:
        (path / s).write_bytes(b"x")
    if index:
        weight_map = {f"w{i}": s for i, s in enumerate(index)}
        (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    return path


class FakeHub:
    """Stands in for snapshot_download; records every call."""

    def __init__(self, cached=None, remote=None):
        self.cached, self.remote, self.calls = cached, remote, []

    def __call__(self, repo, revision=None, allow_patterns=None, local_files_only=False):
        self.calls.append({"repo": repo, "revision": revision, "patterns": allow_patterns, "offline": local_files_only})
        if local_files_only:
            if self.cached is None:
                raise LocalEntryNotFoundError("not cached")
            return str(self.cached)
        return str(self.remote)


def test_split_revision():
    assert split_revision("org/m@abc") == ("org/m", "abc")
    assert split_revision("org/m") == ("org/m", None)


def test_local_path_never_touches_the_hub(tmp_path, monkeypatch):
    hub = FakeHub()
    monkeypatch.setattr(fetch, "snapshot_download", hub)
    model = make_model(tmp_path / "m")
    assert resolve(str(model)) == model
    assert hub.calls == []


def test_complete_cache_is_used_without_network(tmp_path, monkeypatch):
    hub = FakeHub(cached=make_model(tmp_path / "cache"))
    monkeypatch.setattr(fetch, "snapshot_download", hub)
    assert resolve("org/m@abc") == tmp_path / "cache"
    assert [c["offline"] for c in hub.calls] == [True]
    assert hub.calls[0]["revision"] == "abc"


def test_missing_model_downloads_pinned_revision_without_python(tmp_path, monkeypatch):
    hub = FakeHub(cached=None, remote=make_model(tmp_path / "dl"))
    monkeypatch.setattr(fetch, "snapshot_download", hub)
    assert resolve("org/m@abc") == tmp_path / "dl"
    online = hub.calls[-1]
    assert online["offline"] is False and online["revision"] == "abc"
    assert "*.py" not in online["patterns"]


def test_incomplete_cache_triggers_download(tmp_path, monkeypatch):
    broken = make_model(tmp_path / "cache", shards=("model-1.safetensors",), index=("model-1.safetensors", "model-2.safetensors"))
    hub = FakeHub(cached=broken, remote=make_model(tmp_path / "dl"))
    monkeypatch.setattr(fetch, "snapshot_download", hub)
    assert not is_complete(broken)
    assert resolve("org/m") == tmp_path / "dl"


def test_python_files_downloaded_only_when_allowed(tmp_path, monkeypatch):
    hub = FakeHub(cached=None, remote=make_model(tmp_path / "dl"))
    monkeypatch.setattr(fetch, "snapshot_download", hub)
    resolve("org/m", allow_code=True)
    assert "*.py" in hub.calls[-1]["patterns"]


def test_model_code_is_refused_by_default(tmp_path):
    model = make_model(tmp_path / "m", config={"model_type": "x", "model_file": "evil.py"})
    with pytest.raises(ModelCodeError, match="BOLTROUTE_ALLOW_MODEL_CODE"):
        code_override(model)
    assert code_override(model, allow_code=True) == {}


def test_override_disables_model_file_for_normal_models(tmp_path):
    assert code_override(make_model(tmp_path / "m")) == {"model_file": None}


def test_is_cached_asks_about_the_files_boltroute_downloads(tmp_path, monkeypatch):
    # huggingface_hub 2.x calls a partial snapshot incomplete unless the check is
    # limited to the same patterns used to download it.
    hub = FakeHub(cached=make_model(tmp_path / "cache"))
    monkeypatch.setattr(fetch, "snapshot_download", hub)
    assert is_cached("org/m@abc")
    call = hub.calls[0]
    assert call["offline"] and call["revision"] == "abc" and call["patterns"] and "*.py" not in call["patterns"]


def test_is_cached_false_when_missing(monkeypatch):
    monkeypatch.setattr(fetch, "snapshot_download", FakeHub(cached=None))
    assert not is_cached("org/m")
