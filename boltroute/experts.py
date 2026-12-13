# Copyright 2026 Prithvi Rana
# SPDX-License-Identifier: Apache-2.0
"""Expert models that answer queries."""
from typing import Dict, Iterator, List, Optional, Tuple

from mlx_lm import generate, stream_generate
from mlx_lm.sample_utils import make_sampler

from . import config
from .backends import get_backend, split_spec
from .governor import ModelUnavailable
from .memory import Memory
from .models import LOAD_EXTRA_BYTES, LOAD_OVERHEAD, ModelPool, format_chat

_SYSTEM = "You are a helpful assistant running locally on the user's Mac. Answer concisely."

Message = Dict[str, str]


class Expert:
    """An intent's model. `model_name` is an MLX model, or `ollama:<model>` / `lmstudio:<model>`."""

    def __init__(self, name: str, model_name: str, pool: ModelPool):
        self.name = name
        self.model_name = model_name
        self.pool = pool
        self.backend_kind, self.backend_model = split_spec(model_name)

    @property
    def external(self) -> bool:
        return self.backend_kind is not None

    def ensure_ready(self) -> None:
        """Get the model ready to answer, or raise ModelUnavailable (incl. NotEnoughMemory)."""
        if not self.external:
            self.pool.get(self.model_name)
            return
        info = get_backend(self.backend_kind).find(self.backend_model)
        if not info.loaded and info.size:
            # The app will load it on our request: check memory first, and unload
            # BoltRoute's own MLX experts if that makes it fit.
            self.pool.make_room(self.model_name, int(info.size * LOAD_OVERHEAD) + LOAD_EXTRA_BYTES)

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
        if self.external:
            pieces = self.stream_chat(self.build_messages(query, memory), max_tokens=max_tokens)
            return "".join(p.text for p in pieces).strip()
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

        Yields objects with `.text` (the new piece of text); the last one has
        `.finish_reason` ("stop" or "length") plus token counts. MLX models yield
        mlx-lm GenerationResponse objects; Ollama and LM Studio yield backends.Piece.
        """
        if not any(m["role"] == "system" for m in messages):
            messages = [{"role": "system", "content": _SYSTEM}] + list(messages)
        if self.external:
            backend = get_backend(self.backend_kind)
            yield from backend.stream_chat(self.backend_model, messages, max_tokens, temperature, top_p)
            return
        model, tokenizer = self.pool.get(self.model_name)
        prompt = format_chat(tokenizer, messages)
        sampler = make_sampler(temp=temperature, top_p=top_p)
        yield from stream_generate(model, tokenizer, prompt, max_tokens=max_tokens, sampler=sampler)


def ready_expert(
    expert: Expert, experts: Dict[str, Expert], fallback_model: str
) -> Tuple[Expert, Optional[Dict[str, str]]]:
    """Get `expert` ready, or, if it can't answer (not enough memory, Ollama or LM Studio
    not running, model missing, a cloud model), pick an MLX model that is already loaded.

    Returns (expert to use, None) normally, or (stand-in expert, fallback) where fallback is
    {"reason": <kind, e.g. "low-memory">, "detail": <message>}. The stand-in keeps the routed
    intent as its name but answers with a loaded model: the general model if loaded, else the
    most recently used one, else `fallback_model` (the router's model, which is always loaded).
    """
    pool = expert.pool
    try:
        expert.ensure_ready()
        return expert, None
    except ModelUnavailable as e:
        fallback = {"reason": e.kind, "detail": str(e)}
    default = experts.get("default")
    candidates = ([default.model_name] if default else []) + list(reversed(pool.loaded())) + [fallback_model]
    model = next(m for m in candidates if pool.is_loaded(m) or m == fallback_model)
    pool.get(model)
    return Expert(expert.name, model, pool), fallback


def default_experts(pool: ModelPool) -> Dict[str, Expert]:
    return {
        "coding": Expert("coding", config.CODER_MODEL, pool),
        "math": Expert("math", config.MATH_MODEL, pool),
        "default": Expert("default", config.DEFAULT_MODEL, pool),
    }
