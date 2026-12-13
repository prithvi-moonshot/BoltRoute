# Copyright 2026 Prithvi Rana
# SPDX-License-Identifier: Apache-2.0
"""Router that classifies a query's intent."""
from typing import Literal, Optional

from mlx_lm import generate

from . import config
from .models import ModelPool, format_chat

Intent = Literal["coding", "math", "default"]
INTENTS = ("coding", "math", "default")

_SYSTEM = (
    "Classify the user's message. Reply with exactly one word: "
    "coding (writing or fixing code), math (calculation or math problems), "
    "or default (anything else)."
)

_CODING_WORDS = ("code", "program", "python", "javascript", "function", "bug", "compile")
_MATH_WORDS = ("math", "calculate", "sum", "integral", "equation", "solve", "derivative")


class Router:
    def __init__(self, pool: ModelPool, model_name: Optional[str] = None):
        self.pool = pool
        self.model_name = model_name or config.ROUTER_MODEL
        # The router stays in memory for the whole session.
        self.pool.get(self.model_name, pin=True)

    def classify(self, query: str) -> Intent:
        """Return the intent for a query: coding, math or default.

        Uses the router model first; if its answer is not one of the intents,
        falls back to keyword rules.
        """
        model, tokenizer = self.pool.get(self.model_name, pin=True)
        prompt = format_chat(
            tokenizer,
            [{"role": "system", "content": _SYSTEM}, {"role": "user", "content": query}],
        )
        answer = generate(model, tokenizer, prompt=prompt, max_tokens=4).strip().lower()
        for intent in INTENTS:
            if answer.startswith(intent):
                return intent  # type: ignore[return-value]
        return keyword_intent(query)


def keyword_intent(query: str) -> Intent:
    text = query.lower()
    if any(word in text for word in _CODING_WORDS):
        return "coding"
    if any(word in text for word in _MATH_WORDS):
        return "math"
    return "default"
