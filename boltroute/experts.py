# Copyright 2026 Prithvi Rana
# SPDX-License-Identifier: Apache-2.0
"""Expert models that answer queries."""
from typing import Dict, Iterator, List

from mlx_lm import generate, stream_generate
from mlx_lm.sample_utils import make_sampler

from . import config
from .memory import Memory
from .models import ModelPool, format_chat

_SYSTEM = "You are a helpful assistant running locally on the user's Mac. Answer concisely."

Message = Dict[str, str]


class Expert:
    def __init__(self, name: str, model_name: str, pool: ModelPool):
        self.name = name
        self.model_name = model_name
        self.pool = pool

    def build_messages(self, query: str, memory: Memory) -> List[Message]:
        system = _SYSTEM
        facts = memory.get_all()
        if facts:
            system += "\nFacts the user has saved about themselves:\n" + "\n".join(
                f"- {k}: {v}" for k, v in facts.items()
            )
        return [{"role": "system", "content": system}, {"role": "user", "content": query}]

    def generate(self, query: str, memory: Memory, max_tokens: int = config.MAX_TOKENS) -> str:
        """Answer one query (used by the REPL)."""
        # Loads the model on first use; may evict another expert.
        model, tokenizer = self.pool.get(self.model_name)
        prompt = format_chat(tokenizer, self.build_messages(query, memory))
        return generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens).strip()

    def stream_chat(
        self,
        messages: List[Message],
        max_tokens: int = config.MAX_TOKENS,
        temperature: float = 0.0,
        top_p: float = 0.0,
    ) -> Iterator:
        """Stream an answer to a full conversation (used by the server).

        Yields mlx-lm GenerationResponse objects: `.text` is the new piece of
        text, and the last one has `.finish_reason` ("stop" or "length") plus
        token counts.
        """
        model, tokenizer = self.pool.get(self.model_name)
        if not any(m["role"] == "system" for m in messages):
            messages = [{"role": "system", "content": _SYSTEM}] + list(messages)
        prompt = format_chat(tokenizer, messages)
        sampler = make_sampler(temp=temperature, top_p=top_p)
        yield from stream_generate(model, tokenizer, prompt, max_tokens=max_tokens, sampler=sampler)


def default_experts(pool: ModelPool) -> Dict[str, Expert]:
    return {
        "coding": Expert("coding", config.CODER_MODEL, pool),
        "math": Expert("math", config.MATH_MODEL, pool),
        "default": Expert("default", config.DEFAULT_MODEL, pool),
    }
