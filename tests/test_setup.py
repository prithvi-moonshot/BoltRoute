# Copyright 2026 Prithvi Rana
# SPDX-License-Identifier: Apache-2.0
import importlib
import json
import stat

import pytest

import boltroute.setup as setup
from boltroute import config
from boltroute.governor import GIB, MemorySnapshot


@pytest.fixture
def env(tmp_path, monkeypatch):
    path = tmp_path / "home" / "config.json"
    monkeypatch.setattr(config, "CONFIG_FILE", str(path))
    monkeypatch.setattr(setup, "read_memory", lambda: MemorySnapshot(int(16 * GIB), 0, "normal", 0, 0, 0))
    for var in setup.ENV_FOR.values():
        monkeypatch.delenv(var, raising=False)
    state = {"cached": set(), "downloaded": []}
    monkeypatch.setattr(setup, "is_cached", lambda m: m in state["cached"])
    monkeypatch.setattr(setup, "resolve", lambda m: state["downloaded"].append(m))
    state["path"] = path
    return state


def models(pack):
    return [m for _, m, _ in setup.PACKS[pack]["models"]]


def test_recommendation_by_memory():
    assert setup.recommend(8 * GIB) == "standard"
    assert setup.recommend(16 * GIB) == "standard"
    assert setup.recommend(24 * GIB) == "large"
    assert setup.recommend(64 * GIB) == "large"


def test_packs_are_pinned_and_complete():
    for pack in setup.PACKS.values():
        assert [k for k, _, _ in pack["models"]] == ["router_model", "coder_model", "math_model", "default_model"]
        assert all("@" in m and len(m.split("@")[1]) == 40 for _, m, _ in pack["models"])


def test_all_downloaded_saves_without_asking(env):
    env["cached"] = set(models("standard"))
    assert setup.run(out=lambda s: None, interactive=False) == 0
    assert env["downloaded"] == []
    saved = json.loads(env["path"].read_text())
    assert saved["pack"] == "standard" and saved["coder_model"] == models("standard")[1]
    assert stat.S_IMODE(env["path"].stat().st_mode) == 0o600


def test_never_downloads_without_consent(env):
    out = []
    assert setup.run(pack="large", out=out.append, interactive=False) == 1
    assert env["downloaded"] == [] and not env["path"].exists()
    assert any("boltroute init --yes" in line for line in out)
    assert setup.run(pack="large", ask=lambda q: "n", out=lambda s: None, interactive=True) == 1
    assert env["downloaded"] == [] and not env["path"].exists()


def test_downloads_only_missing_models_after_yes(env):
    env["cached"] = {models("standard")[0]}
    asked = []
    assert setup.run(ask=lambda q: asked.append(q) or "y", out=lambda s: None, interactive=True) == 0
    assert env["downloaded"] == models("standard")[1:]
    assert "2.6 GB" in asked[0]
    assert env["path"].exists()


def test_yes_flag_skips_prompt(env):
    assert setup.run(pack="standard", yes=True, ask=lambda q: pytest.fail("asked"), out=lambda s: None) == 0
    assert env["downloaded"] == models("standard")


def test_warns_when_env_overrides(env, monkeypatch):
    env["cached"] = set(models("standard"))
    monkeypatch.setenv("BOLTROUTE_CODER_MODEL", "ollama:qwen2.5-coder:1.5b")
    out = []
    setup.run(out=out.append, interactive=False)
    assert any("BOLTROUTE_CODER_MODEL is set" in line for line in out)


def test_save_keeps_other_settings(env):
    env["path"].parent.mkdir(parents=True)
    env["path"].write_text(json.dumps({"something_else": 1}))
    setup.save("standard")
    saved = json.loads(env["path"].read_text())
    assert saved["something_else"] == 1 and saved["pack"] == "standard"


def test_config_priority_env_then_file_then_default(tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"coder_model": "from-file", "math_model": "math-from-file"}))
    monkeypatch.setenv("BOLTROUTE_CONFIG", str(path))
    monkeypatch.setenv("BOLTROUTE_MATH_MODEL", "math-from-env")
    monkeypatch.delenv("BOLTROUTE_CODER_MODEL", raising=False)
    monkeypatch.delenv("BOLTROUTE_DEFAULT_MODEL", raising=False)
    try:
        importlib.reload(config)
        assert config.CODER_MODEL == "from-file"
        assert config.MATH_MODEL == "math-from-env"
        assert config.DEFAULT_MODEL.startswith("mlx-community/Qwen2.5-1.5B-Instruct-4bit@")
    finally:
        monkeypatch.undo()
        importlib.reload(config)
