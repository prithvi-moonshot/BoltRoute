# Copyright 2026 Prithvi Rana
# SPDX-License-Identifier: Apache-2.0
from collections import Counter

import pytest

from boltroute.examples import EXAMPLES
from boltroute.models import ModelPool
from boltroute.router import Router
from tests.conftest import SMALL_EXAMPLES


def test_picks_closest_intent(fake_mlx):
    r = Router(ModelPool(), model_name="r", examples=SMALL_EXAMPLES)
    assert r.classify("write a javascript function") == "coding"
    assert r.classify("solve the integral") == "math"
    assert r.classify("a poem about the weather") == "default"


def test_scores_cover_every_intent(fake_mlx):
    r = Router(ModelPool(), model_name="r", examples=SMALL_EXAMPLES)
    scores = r.scores("python bug")
    assert set(scores) == {"coding", "math", "default"}
    assert max(scores, key=scores.get) == "coding"


def test_custom_intents(fake_mlx):
    r = Router(ModelPool(), model_name="r", examples=[("python code", "dev"), ("a story", "chat")])
    assert r.intents == ["chat", "dev"]
    assert r.classify("python function") == "dev"


def test_requires_examples(fake_mlx):
    with pytest.raises(ValueError):
        Router(ModelPool(), model_name="r", examples=[])


def test_router_model_is_pinned(fake_mlx):
    pool = ModelPool(max_loaded=1)
    Router(pool, model_name="r", examples=SMALL_EXAMPLES)
    pool.get("x")
    pool.get("y")
    assert "r" in pool.loaded()


def test_builtin_examples_are_balanced():
    counts = Counter(intent for _, intent in EXAMPLES)
    assert set(counts) == {"coding", "math", "default"}
    assert min(counts.values()) >= 20
