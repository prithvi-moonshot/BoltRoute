# Copyright 2026 Prithvi Rana
# SPDX-License-Identifier: Apache-2.0
import sys

import pytest

from boltroute.experts import Expert, ready_expert
from boltroute.governor import GIB, Governor, MemorySnapshot, NotEnoughMemory, read_memory
from boltroute.models import estimate_bytes
from tests.conftest import budget_pool


def snap(available_gb, pressure="normal", mlx_active_gb=0.0, mlx_limit_gb=0.0):
    return MemorySnapshot(int(16 * GIB), int(available_gb * GIB), pressure, 0, int(mlx_active_gb * GIB), int(mlx_limit_gb * GIB))


def gov(**kw):
    s = snap(**kw)
    return Governor(min_free_bytes=2 * GIB, reader=lambda: s)


# ---- decisions ----

def test_fits_with_reserve_left():
    assert gov(available_gb=4).check(int(1.5 * GIB)).ok


def test_refuses_when_reserve_would_be_eaten():
    d = gov(available_gb=3).check(int(1.5 * GIB))
    assert not d.ok and "keeping at least 2.0 GB" in d.reason


def test_warning_pressure_doubles_reserve():
    assert not gov(available_gb=5, pressure="warning").check(int(1.5 * GIB)).ok
    assert gov(available_gb=6, pressure="warning").check(int(1.5 * GIB)).ok


def test_critical_pressure_refuses_everything():
    d = gov(available_gb=12, pressure="critical").check(1)
    assert not d.ok and "critical" in d.reason


def test_unloading_own_models_counts():
    assert gov(available_gb=2.5).check(int(1.5 * GIB), freeable=int(1.5 * GIB)).ok


def test_gpu_working_set_limit():
    d = gov(available_gb=10, mlx_active_gb=10, mlx_limit_gb=11).check(int(1.5 * GIB))
    assert not d.ok and "working-set" in d.reason


@pytest.mark.skipif(sys.platform != "darwin", reason="reads macOS memory")
def test_reads_real_macos_memory():
    s = read_memory()
    assert s.total > 0 and 0 <= s.available <= s.total
    assert s.pressure in {"normal", "warning", "critical"}
    assert s.swap_used >= 0 and "GB free" in s.describe()


def test_estimate_bytes(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"x" * 1000)
    assert estimate_bytes(tmp_path) > 1000
    assert estimate_bytes(tmp_path / "missing") == 0


# ---- the pool ----

def test_unloads_oldest_until_new_model_fits(fake_mlx):
    pool = budget_pool(10, {"a": 4, "b": 4, "c": 5})
    pool.get("a"), pool.get("b")
    pool.get("c")  # needs 5, only 2 free: unloading a (oldest) is enough
    assert pool.loaded() == ["b", "c"]


def test_refuses_without_unloading_when_it_cannot_fit(fake_mlx):
    pool = budget_pool(10, {"a": 4, "huge": 12})
    pool.get("a")
    with pytest.raises(NotEnoughMemory):
        pool.get("huge")
    assert pool.loaded() == ["a"]  # kept as a fallback


def test_router_is_pinned_and_never_unloaded(fake_mlx):
    pool = budget_pool(10, {"r": 1, "a": 4, "b": 8})
    pool.get("r", pin=True)
    pool.get("a")
    pool.get("b")  # 1 + 4 + 8 > 10: unloads a, never r
    assert pool.loaded() == ["r", "b"]


def test_status_reports_models_and_memory(fake_mlx):
    pool = budget_pool(10, {"r": 1, "a": 4})
    pool.get("r", pin=True), pool.get("a")
    status = pool.status()
    assert [(m["model"], m["estimated_bytes"], m["pinned"]) for m in status["loaded"]] == [("r", 1, True), ("a", 4, False)]
    assert status["memory"]["available"] == 5


# ---- fallback ----

def experts_for(pool):
    return {n: Expert(n, n + "-model", pool) for n in ("coding", "math", "default")}


def test_fallback_prefers_loaded_general_model(fake_mlx):
    pool = budget_pool(10, {"router": 1, "default-model": 3, "coding-model": 20})
    pool.get("router", pin=True)
    experts = experts_for(pool)
    pool.get("default-model")
    expert, reason = ready_expert(experts["coding"], experts, "router")
    assert expert.name == "coding" and expert.model_name == "default-model"
    assert reason["reason"] == "low-memory" and "Not loading coding-model" in reason["detail"]


def test_fallback_uses_router_model_when_nothing_else_is_loaded(fake_mlx):
    pool = budget_pool(10, {"router": 1, "coding-model": 20})
    pool.get("router", pin=True)
    experts = experts_for(pool)
    expert, reason = ready_expert(experts["coding"], experts, "router")
    assert expert.model_name == "router" and reason


def test_no_fallback_when_it_fits(fake_mlx):
    pool = budget_pool(10, {"router": 1, "coding-model": 2})
    pool.get("router", pin=True)
    experts = experts_for(pool)
    expert, reason = ready_expert(experts["coding"], experts, "router")
    assert expert is experts["coding"] and reason is None
