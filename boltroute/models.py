# Copyright 2026 Prithvi Rana
# SPDX-License-Identifier: Apache-2.0
"""Loading and unloading MLX models on demand."""
from collections import OrderedDict
from typing import Any, Dict, List, Tuple

from mlx_lm import load

from . import config
from .fetch import code_override, resolve

ModelPair = Tuple[Any, Any]  # (model, tokenizer)


def _load(name: str) -> ModelPair:
    allow_code = config.ALLOW_MODEL_CODE
    path = resolve(name, allow_code=allow_code)
    model, tokenizer = load(str(path), model_config=code_override(path, allow_code=allow_code))
    # Some MLX conversions stop only on <|endoftext|> while the chat template ends
    # each turn with the tokenizer's own eos token (e.g. <|im_end|>). Register it
    # as a stop token so the marker never leaks into answers.
    eos = getattr(tokenizer, "eos_token", None)
    if eos and hasattr(tokenizer, "add_eos_token"):
        try:
            tokenizer.add_eos_token(eos)
        except ValueError:
            pass
    return model, tokenizer


def _free_memory() -> None:
    """Return freed buffers to the system after a model is dropped."""
    try:
        import mlx.core as mx

        mx.clear_cache()
    except Exception:  # pragma: no cover - best effort only
        pass


class ModelPool:
    """Loads models lazily and keeps at most `max_loaded` unpinned models in memory.

    Pinned models (the router) are never evicted. Asking for a model that is
    already loaded returns the same instance, so two roles can share one model.
    Unpinned models are evicted least-recently-used first.
    """

    def __init__(self, max_loaded: int = 1):
        if max_loaded < 1:
            raise ValueError("max_loaded must be at least 1")
        self.max_loaded = max_loaded
        self._pinned: Dict[str, ModelPair] = {}
        self._loaded: "OrderedDict[str, ModelPair]" = OrderedDict()

    def get(self, name: str, pin: bool = False) -> ModelPair:
        if name in self._pinned:
            return self._pinned[name]
        if name in self._loaded:
            pair = self._loaded.pop(name)
        else:
            pair = _load(name)
        if pin:
            self._pinned[name] = pair
            return pair
        self._loaded[name] = pair
        while len(self._loaded) > self.max_loaded:
            self._loaded.popitem(last=False)
            _free_memory()
        return pair

    def loaded(self) -> List[str]:
        """Names of models currently in memory, pinned first."""
        return list(self._pinned) + list(self._loaded)


def format_chat(tokenizer: Any, messages: List[Dict[str, str]]) -> str:
    """Render messages with the model's chat template, or plain text if it has none."""
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    lines = [f"{m['role'].capitalize()}: {m['content']}" for m in messages]
    return "\n".join(lines) + "\nAssistant:"
