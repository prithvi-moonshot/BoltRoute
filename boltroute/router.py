# Copyright 2026 Prithvi Rana
# SPDX-License-Identifier: Apache-2.0
"""Router that classifies a query's intent.

The router does not generate text. It embeds the query with the resident router
model (mean of its final hidden states) and picks the intent whose labeled
examples are closest on average (cosine similarity to each intent's centroid).
"""
from typing import Dict, Iterable, Optional, Tuple

import mlx.core as mx

from . import config
from .examples import EXAMPLES
from .models import ModelPool

MAX_EMBED_TOKENS = 512


def embed(model, tokenizer, text: str) -> mx.array:
    """Unit-length embedding of `text`: mean of the model's final hidden states."""
    ids = tokenizer.encode(text, add_special_tokens=False)[:MAX_EMBED_TOKENS] or [0]
    # Work in float32: in the model's float16 the squared norm can overflow to
    # infinity, which turned some embeddings into all zeros.
    hidden = model.model(mx.array([ids]))[0].astype(mx.float32)
    vec = hidden.mean(axis=0)
    return vec / mx.linalg.norm(vec)


class Router:
    def __init__(
        self,
        pool: ModelPool,
        model_name: Optional[str] = None,
        examples: Iterable[Tuple[str, str]] = EXAMPLES,
    ):
        self.pool = pool
        self.model_name = model_name or config.ROUTER_MODEL
        # The router stays in memory for the whole session.
        model, tokenizer = self.pool.get(self.model_name, pin=True)

        by_intent: Dict[str, list] = {}
        for text, intent in examples:
            by_intent.setdefault(intent, []).append(embed(model, tokenizer, text))
        if not by_intent:
            raise ValueError("Router needs at least one labeled example")
        self.intents = sorted(by_intent)
        centroids = mx.stack([mx.stack(v).mean(axis=0) for v in (by_intent[i] for i in self.intents)])
        self._centroids = centroids / mx.linalg.norm(centroids, axis=1, keepdims=True)
        mx.eval(self._centroids)

    def scores(self, query: str) -> Dict[str, float]:
        """Cosine similarity of the query to each intent."""
        model, tokenizer = self.pool.get(self.model_name, pin=True)
        sims = (self._centroids @ embed(model, tokenizer, query)).tolist()
        return dict(zip(self.intents, sims))

    def classify(self, query: str) -> str:
        """Return the intent closest to the query (by default: coding, math or default)."""
        scores = self.scores(query)
        return max(scores, key=scores.get)
