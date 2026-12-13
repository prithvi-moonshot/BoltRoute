# Copyright 2026 Prithvi Rana
# SPDX-License-Identifier: Apache-2.0
"""Router that classifies a query's intent.

The router does not generate text. It embeds the query with the resident router
model (mean of its final hidden states) and picks the intent whose labeled
examples are closest on average (cosine similarity to each intent's centroid).
"""
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import mlx.core as mx

from . import config
from .examples import EXAMPLES
from .feedback import FeedbackStore
from .models import ModelPool

MAX_EMBED_TOKENS = 512

# A correction applies to messages at least this similar to the corrected one.
# Measured on the router model: close rewordings of a corrected message score
# 0.962-0.990, while related-but-different messages reach 0.957 (e.g. "how do I
# speed up my python code?" vs a "my laptop is slow" correction: 0.937). So
# corrections apply to close rewordings only.
FEEDBACK_MATCH = 0.96


def embed(model, tokenizer, text: str) -> mx.array:
    """Unit-length embedding of `text`: mean of the model's final hidden states."""
    ids = tokenizer.encode(text, add_special_tokens=False)[:MAX_EMBED_TOKENS] or [0]
    # Work in float32: in the model's float16 the squared norm can overflow to
    # infinity, which turned some embeddings into all zeros.
    hidden = model.model(mx.array([ids]))[0].astype(mx.float32)
    vec = hidden.mean(axis=0)
    return vec / mx.linalg.norm(vec)


@dataclass
class Route:
    intent: str
    scores: Dict[str, float]
    decided_by: str  # "examples", "low-confidence" or "feedback"


class Router:
    """Picks an intent for a message.

    1. Feedback: if you corrected the router on a message at least
       FEEDBACK_MATCH similar to this one, use your correction.
    2. Otherwise, the intent whose labeled examples are closest on average.
    3. If even the closest intent scores below `min_score`, the message is
       unlike every example (e.g. "lol", "double it"): use `fallback_intent`
       (the general model), which can handle anything.
    """

    def __init__(
        self,
        pool: ModelPool,
        model_name: Optional[str] = None,
        examples: Iterable[Tuple[str, str]] = EXAMPLES,
        feedback: Optional[FeedbackStore] = None,
        min_score: Optional[float] = None,
        fallback_intent: str = "default",
    ):
        self.pool = pool
        self.model_name = model_name or config.ROUTER_MODEL
        self.feedback = feedback
        self.min_score = config.MIN_ROUTE_SCORE if min_score is None else min_score
        self.fallback_intent = fallback_intent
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

        self._fb_vecs: list = []
        self._fb_intents: List[str] = []
        for text, intent in (feedback.load() if feedback else []):
            self._remember(text, intent)

    def _embed(self, text: str) -> mx.array:
        model, tokenizer = self.pool.get(self.model_name, pin=True)
        return embed(model, tokenizer, text)

    def _remember(self, text: str, intent: str) -> None:
        if intent in self.intents:
            vec = self._embed(text)
            # Evaluate now: MLX arrays are tied to the thread that creates them, and the
            # server learns on one request thread but routes on others.
            mx.eval(vec)
            self._fb_vecs.append(vec)
            self._fb_intents.append(intent)

    def learn(self, text: str, intent: str) -> None:
        """Record a correction: messages like `text` should go to `intent`."""
        if intent not in self.intents:
            raise ValueError(f"Unknown intent '{intent}'. Use one of: {', '.join(self.intents)}.")
        if self.feedback:
            self.feedback.add(text, intent)
        self._remember(text, intent)

    def scores(self, query: str) -> Dict[str, float]:
        """Cosine similarity of the query to each intent's examples."""
        sims = (self._centroids @ self._embed(query)).tolist()
        return dict(zip(self.intents, sims))

    def route(self, query: str) -> Route:
        vec = self._embed(query)
        scores = dict(zip(self.intents, (self._centroids @ vec).tolist()))
        if self._fb_vecs:
            sims = (mx.stack(self._fb_vecs) @ vec).tolist()
            best = max(range(len(sims)), key=sims.__getitem__)
            if sims[best] >= FEEDBACK_MATCH:
                return Route(self._fb_intents[best], scores, "feedback")
        intent = max(scores, key=scores.get)
        if scores[intent] < self.min_score and self.fallback_intent in scores:
            return Route(self.fallback_intent, scores, "low-confidence")
        return Route(intent, scores, "examples")

    def classify(self, query: str) -> str:
        """Return the intent for a message (by default: coding, math or default)."""
        return self.route(query).intent
