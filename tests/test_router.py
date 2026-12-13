# Copyright 2026 Prithvi Rana
# SPDX-License-Identifier: Apache-2.0
from boltroute.models import ModelPool
from boltroute.router import Router, keyword_intent


def test_uses_model_answer(fake_mlx):
    fake_mlx.router_reply = "Coding"
    assert Router(ModelPool(), model_name="r").classify("anything") == "coding"


def test_falls_back_to_keywords_on_unclear_answer(fake_mlx):
    fake_mlx.router_reply = "hmm"
    r = Router(ModelPool(), model_name="r")
    assert r.classify("solve this equation") == "math"
    assert r.classify("fix my python bug") == "coding"
    assert r.classify("hello there") == "default"


def test_router_model_is_pinned(fake_mlx):
    pool = ModelPool(max_loaded=1)
    Router(pool, model_name="r")
    pool.get("x")
    pool.get("y")
    assert "r" in pool.loaded()


def test_keyword_intent():
    assert keyword_intent("Write a JavaScript function") == "coding"
    assert keyword_intent("calculate 2+2") == "math"
    assert keyword_intent("tell me a story") == "default"
