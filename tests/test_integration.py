# Copyright 2026 Prithvi Rana
# SPDX-License-Identifier: Apache-2.0
from boltroute import config
from boltroute.experts import default_experts
from boltroute.memory import Memory
from boltroute.models import ModelPool
from boltroute.router import Router
from tests.conftest import SMALL_EXAMPLES


def test_pipeline_loads_only_the_chosen_expert(fake_mlx):
    pool = ModelPool(max_loaded=1)
    router = Router(pool, examples=SMALL_EXAMPLES)
    experts = default_experts(pool)
    assert fake_mlx.loads == [config.ROUTER_MODEL]

    query = "write a python function"
    reply = experts[router.classify(query)].generate(query, Memory())
    assert reply.startswith(config.CODER_MODEL + "::")
    assert pool.loaded() == [config.ROUTER_MODEL, config.CODER_MODEL]

    query = "solve this equation"
    experts[router.classify(query)].generate(query, Memory())
    # max_loaded=1: the coder was evicted to make room for the math expert.
    assert pool.loaded() == [config.ROUTER_MODEL, config.MATH_MODEL]


def test_router_builds_from_builtin_examples(fake_mlx):
    router = Router(ModelPool())
    assert router.intents == ["coding", "default", "math"]


def test_saved_facts_reach_the_prompt(fake_mlx):
    pool = ModelPool()
    mem = Memory()
    mem.add_fact("favorite_color", "blue")
    reply = default_experts(pool)["default"].generate("what is my favorite color?", mem)
    assert "favorite_color: blue" in reply
