# Copyright 2026 Prithvi Rana
# SPDX-License-Identifier: Apache-2.0
"""Test fakes: replace mlx-lm loading and generation so no real models are needed."""
import pytest


class FakeTokenizer:
    def __init__(self, chat_template=None):
        self.chat_template = chat_template

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False):
        return "<chat>" + "|".join(f"{m['role']}={m['content']}" for m in messages) + "</chat>"


class FakeModel:
    def __init__(self, name, reply=""):
        self.name = name
        self.reply = reply


@pytest.fixture
def fake_mlx(monkeypatch):
    """Patch load/generate everywhere they are imported. Returns a control object."""
    import boltroute.experts as experts
    import boltroute.models as models
    import boltroute.router as router

    class Control:
        loads = []
        router_reply = "default"

    def fake_load(name):
        Control.loads.append(name)
        return FakeModel(name), FakeTokenizer(chat_template="tmpl")

    def fake_generate(model, tokenizer, prompt, **kwargs):
        if "Classify the user's message" in prompt:
            return Control.router_reply
        return f"{model.name}::{prompt}"

    monkeypatch.setattr(models, "load", fake_load)
    monkeypatch.setattr(models, "_free_memory", lambda: None)
    monkeypatch.setattr(router, "generate", fake_generate)
    monkeypatch.setattr(experts, "generate", fake_generate)
    return Control
