# Copyright 2026 Prithvi Rana
# SPDX-License-Identifier: Apache-2.0
import pytest

from boltroute.models import ModelPool, format_chat
from tests.conftest import FakeTokenizer


def test_loads_lazily_and_reuses_instances(fake_mlx):
    pool = ModelPool(max_loaded=2)
    assert fake_mlx.loads == []
    first = pool.get("a")
    assert pool.get("a") is first
    assert fake_mlx.loads == ["a"]


def test_evicts_least_recently_used(fake_mlx):
    pool = ModelPool(max_loaded=2)
    pool.get("a")
    pool.get("b")
    pool.get("a")  # a is now most recent
    pool.get("c")  # evicts b
    assert pool.loaded() == ["a", "c"]


def test_pinned_models_are_never_evicted(fake_mlx):
    pool = ModelPool(max_loaded=1)
    pool.get("router", pin=True)
    pool.get("x")
    pool.get("y")
    assert pool.loaded() == ["router", "y"]


def test_registers_tokenizer_eos_as_stop_token(fake_mlx):
    ModelPool().get("a")
    assert "<eot>" in fake_mlx.tokenizers[0].eos_token_ids


def test_rejects_zero_capacity():
    with pytest.raises(ValueError):
        ModelPool(max_loaded=0)


def test_format_chat_uses_template_when_present():
    msgs = [{"role": "user", "content": "hi"}]
    assert format_chat(FakeTokenizer(chat_template="t"), msgs) == "<chat>user=hi</chat>"
    assert format_chat(FakeTokenizer(), msgs) == "User: hi\nAssistant:"
