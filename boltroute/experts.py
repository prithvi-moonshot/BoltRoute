# Copyright 2026 Prithvi Rana
# SPDX-License-Identifier: Apache-2.0
"""Expert models that answer queries."""
from typing import Dict

from mlx_lm import generate

from . import config
from .memory import Memory
from .models import ModelPool, format_chat

_SYSTEM = "You are a helpful assistant running locally on the user's Mac. Answer concisely."


class Expert:
    def __init__(self, name: str, model_name: str, pool: ModelPool):
        self.name = name
        self.model_name = model_name
        self.pool = pool

    def build_messages(self, query: str, memory: Memory):
        system = _SYSTEM
        facts = memory.get_all()
        if facts:
            system += "\nFacts the user has saved about themselves:\n" + "\n".join(
                f"- {k}: {v}" for k, v in facts.items()
            )
        return [{"role": "system", "content": system}, {"role": "user", "content": query}]

    def generate(self, query: str, memory: Memory, max_tokens: int = config.MAX_TOKENS) -> str:
        # Loads the model on first use; may evict another expert.
        model, tokenizer = self.pool.get(self.model_name)
        prompt = format_chat(tokenizer, self.build_messages(query, memory))
        return generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens).strip()


def default_experts(pool: ModelPool) -> Dict[str, Expert]:
    return {
        "coding": Expert("coding", config.CODER_MODEL, pool),
        "math": Expert("math", config.MATH_MODEL, pool),
        "default": Expert("default", config.DEFAULT_MODEL, pool),
    }
