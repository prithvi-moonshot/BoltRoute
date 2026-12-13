# Copyright 2026 Prithvi Rana
# SPDX-License-Identifier: Apache-2.0
"""Test fakes: replace mlx-lm loading, generation and embedding so no real models are needed."""
import mlx.core as mx
import pytest

KEYWORDS = {
    "coding": ("code", "python", "function", "bug", "javascript"),
    "math": ("solve", "sum", "equation", "integral", "plus"),
    "default": ("story", "hello", "poem", "weather"),
}

SMALL_EXAMPLES = [
    ("write python code", "coding"),
    ("fix this bug in my function", "coding"),
    ("solve this equation", "math"),
    ("sum these numbers", "math"),
    ("tell me a story", "default"),
    ("hello", "default"),
]


class FakeTokenizer:
    def __init__(self, chat_template=None):
        self.chat_template = chat_template
        self.eos_token = "<eot>"
        self.eos_token_ids = {0}

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False):
        return "<chat>" + "|".join(f"{m['role']}={m['content']}" for m in messages) + "</chat>"

    def add_eos_token(self, token):
        self.eos_token_ids.add(token)


class FakeModel:
    def __init__(self, name):
        self.name = name


def fake_embed(model, tokenizer, text):
    """Bag-of-keywords embedding: one dimension per intent."""
    text = text.lower()
    vec = mx.array([sum(w in text for w in KEYWORDS[k]) + 0.01 for k in ("coding", "math", "default")])
    return vec / mx.linalg.norm(vec)


@pytest.fixture
def fake_mlx(monkeypatch):
    """Patch load/generate/embed everywhere they are used. Returns a control object."""
    import boltroute.experts as experts
    import boltroute.models as models
    import boltroute.router as router

    class Control:
        loads = []
        tokenizers = []

    def fake_load(name, **kwargs):
        Control.loads.append(name)
        tok = FakeTokenizer(chat_template="tmpl")
        Control.tokenizers.append(tok)
        return FakeModel(name), tok

    def fake_generate(model, tokenizer, prompt, **kwargs):
        return f"{model.name}::{prompt}"

    monkeypatch.setattr(models, "resolve", lambda name, allow_code=False: name)
    monkeypatch.setattr(models, "code_override", lambda path, allow_code=False: {"model_file": None})
    monkeypatch.setattr(models, "load", fake_load)
    monkeypatch.setattr(models, "_free_memory", lambda: None)
    monkeypatch.setattr(router, "embed", fake_embed)
    monkeypatch.setattr(experts, "generate", fake_generate)
    return Control
