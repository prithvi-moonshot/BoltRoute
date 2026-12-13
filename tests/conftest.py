# Copyright 2026 Prithvi Rana
# SPDX-License-Identifier: Apache-2.0
"""Test fakes: replace mlx-lm loading, generation and embedding so no real models are needed."""
import mlx.core as mx
import pytest

from boltroute.governor import Decision, MemorySnapshot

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


class BudgetGovernor:
    """Fake governor: the Mac has `budget` bytes, and BoltRoute's loaded models use their sizes."""

    def __init__(self, budget=10**15, pressure="normal"):
        self.budget, self.pressure, self.pool = budget, pressure, None

    def used(self):
        return sum(self.pool._sizes.get(n, 0) for n in self.pool.loaded()) if self.pool else 0

    def snapshot(self):
        return MemorySnapshot(self.budget, self.budget - self.used(), self.pressure, 0, self.used(), 0)

    def check(self, need, freeable=0):
        ok = self.pressure != "critical" and self.budget - self.used() + freeable - need >= 0
        return Decision(ok, "fits" if ok else "not enough memory in test budget", self.snapshot())


def budget_pool(budget, sizes, max_loaded=3, pressure="normal"):
    """A ModelPool whose models have the given sizes and whose Mac has `budget` bytes."""
    import boltroute.models as models

    gov = BudgetGovernor(budget, pressure)
    pool = models.ModelPool(max_loaded=max_loaded, governor=gov)
    gov.pool = pool
    models.estimate_bytes = lambda path: sizes.get(str(path), 0)
    return pool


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
    monkeypatch.setattr(models, "Governor", BudgetGovernor)
    monkeypatch.setattr(models, "estimate_bytes", models.estimate_bytes)  # restored after each test
    monkeypatch.setattr(models, "_free_memory", lambda: None)
    monkeypatch.setattr(router, "embed", fake_embed)
    monkeypatch.setattr(experts, "generate", fake_generate)
    return Control
