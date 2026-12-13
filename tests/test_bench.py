# Copyright 2026 Prithvi Rana
# SPDX-License-Identifier: Apache-2.0
import json
from dataclasses import dataclass
from typing import Optional

import pytest

import boltroute.bench as bench
from boltroute import config
from boltroute.bench_data import ROUTING_CASES, SPEED_PROMPTS
from boltroute.examples import EXAMPLES
from boltroute.experts import Expert
from tests.conftest import budget_pool


@dataclass
class Piece:
    text: str
    finish_reason: Optional[str] = None
    prompt_tokens: int = 10
    generation_tokens: int = 3
    prompt_tps: float = 500.0
    generation_tps: float = 80.0
    peak_memory: float = 1.1


def fake_stream(model, tokenizer, prompt, max_tokens=256, sampler=None):
    for i in range(3):
        yield Piece("x", "stop" if i == 2 else None, generation_tokens=i + 1)


@pytest.fixture
def fake_bench(fake_mlx, monkeypatch):
    import boltroute.experts as experts

    monkeypatch.setattr(experts, "stream_generate", fake_stream)
    monkeypatch.setattr(experts, "make_sampler", lambda **kw: None)
    cached = {config.ROUTER_MODEL, config.CODER_MODEL}
    monkeypatch.setattr(bench, "is_cached", lambda name: name in cached)
    return cached


def test_bundled_data_is_sane():
    assert len(ROUTING_CASES) == 50
    assert {intent for _, intent, _ in ROUTING_CASES} == {"coding", "math", "default"}
    # Accuracy must not be measured on the router's own examples.
    assert not {t for t, _ in EXAMPLES} & {t for t, _, _ in ROUTING_CASES}
    assert set(SPEED_PROMPTS) == {"coding", "math", "default"}


def test_routing_accuracy_and_misses():
    from boltroute.router import Route

    class Router:
        def route(self, text):
            return Route("coding" if "code" in text else "default", {}, "examples")

    cases = [("write code", "coding", "clear"), ("hello", "default", "clear"), ("2+2", "math", "ambiguous")]
    r = bench.bench_routing(Router(), cases)
    assert (r["correct"], r["total"], r["accuracy"]) == (2, 3, 0.667)
    assert r["by_kind"] == {"clear": {"correct": 2, "total": 2}, "ambiguous": {"correct": 0, "total": 1}}
    assert r["misses"] == [{"message": "2+2", "expected": "math", "got": "default"}]
    assert r["median_ms"] is not None and r["decided_by"] == {"examples": 3}


def test_run_measures_downloaded_models_and_skips_the_rest(fake_bench):
    result = bench.run(log=lambda m: None)
    models = result["models"]
    assert models["coding"]["load_s"] >= 0 and models["coding"]["generation_tps"] == 80.0
    assert models["coding"]["first_token_ms"] >= 0 and len(models["coding"]["runs"]) == 3
    assert "not downloaded" in models["math"]["skipped"] and "not downloaded" in models["default"]["skipped"]
    assert result["routing"]["total"] == 50
    assert result["system"]["memory_gb"] >= 0
    json.dumps(result)  # shareable as JSON
    report = bench.format_report(result)
    assert "skipped: not downloaded" in report and "Not measured: answer quality" in report


def test_shared_model_is_measured_once(fake_bench, monkeypatch):
    monkeypatch.setattr(config, "MATH_MODEL", config.CODER_MODEL)
    models = bench.run(log=lambda m: None)["models"]
    assert models["math"] == {"model": config.CODER_MODEL, "same_as": "coding"}


def test_requires_router_without_download(fake_bench, monkeypatch):
    monkeypatch.setattr(bench, "is_cached", lambda name: False)
    with pytest.raises(SystemExit, match="router model isn't downloaded"):
        bench.run(log=lambda m: None)


def test_model_that_does_not_fit_is_skipped(fake_bench):
    pool = budget_pool(10, {"big": 50})
    r = bench.bench_model(pool, Expert("coding", "big", pool), ["hi"], 8)
    assert r["skipped"].startswith("not enough memory")


def test_main_writes_json(fake_bench, tmp_path, capsys):
    path = tmp_path / "bench.json"
    bench.main(download=False, max_tokens=8, json_path=str(path))
    assert json.loads(path.read_text())["routing"]["total"] == 50
    assert "Full results saved" in capsys.readouterr().out
