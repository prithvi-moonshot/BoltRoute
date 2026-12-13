# Copyright 2026 Prithvi Rana
# SPDX-License-Identifier: Apache-2.0
from boltroute import config
from boltroute.experts import default_experts
from boltroute.memory import Memory
from boltroute.models import ModelPool
from boltroute.router import Router


def test_pipeline_loads_only_the_chosen_expert(fake_mlx):
    pool = ModelPool(max_loaded=1)
    router = Router(pool)
    experts = default_experts(pool)
    assert fake_mlx.loads == [config.ROUTER_MODEL]

    fake_mlx.router_reply = "coding"
    intent = router.classify("write a function")
    reply = experts[intent].generate("write a function", Memory())
    assert reply.startswith(config.CODER_MODEL + "::")
    assert pool.loaded() == [config.ROUTER_MODEL, config.CODER_MODEL]

    fake_mlx.router_reply = "math"
    experts[router.classify("2+2")].generate("2+2", Memory())
    # max_loaded=1: the coder was evicted to make room for the math expert.
    assert pool.loaded() == [config.ROUTER_MODEL, config.MATH_MODEL]


def test_saved_facts_reach_the_prompt(fake_mlx):
    pool = ModelPool()
    mem = Memory()
    mem.add_fact("favorite_color", "blue")
    reply = default_experts(pool)["default"].generate("what is my favorite color?", mem)
    assert "favorite_color: blue" in reply
