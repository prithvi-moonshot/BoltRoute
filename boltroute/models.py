# Copyright 2026 Prithvi Rana
# SPDX-License-Identifier: Apache-2.0
"""Loading and unloading MLX models on demand."""
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from mlx_lm import load

from . import config
from .fetch import code_override, resolve
from .governor import Governor, NotEnoughMemory

ModelPair = Tuple[Any, Any]  # (model, tokenizer)

# Memory a model needs beyond its weight files: KV cache and activations for
# typical requests. Measured: a 0.84 GB 4-bit 1.5B model uses ~0.81 GB loaded
# and ~0.9 GB while answering, so this estimate errs on the safe side.
LOAD_OVERHEAD = 1.15
LOAD_EXTRA_BYTES = 256 * 1024**2


def estimate_bytes(path) -> int:
    """Memory a model will need once loaded, estimated from its weight files."""
    weights = sum(f.stat().st_size for f in Path(path).glob("model*.safetensors"))
    return int(weights * LOAD_OVERHEAD) + LOAD_EXTRA_BYTES if weights else 0


def _load(path) -> ModelPair:
    allow_code = config.ALLOW_MODEL_CODE
    model, tokenizer = load(str(path), model_config=code_override(Path(path), allow_code=allow_code))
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
    """Loads models lazily, within limits on count and on memory.

    - At most `max_loaded` unpinned models stay in memory; pinned models (the
      router) are never unloaded and don't count.
    - Before loading, the governor checks the Mac has room. BoltRoute first
      checks whether the model would fit after unloading all of its own unpinned
      models; if not, it raises NotEnoughMemory and unloads nothing, so loaded
      models stay available as fallbacks. If so, it unloads least-recently-used
      models one at a time until the model fits.
    - Asking for a loaded model returns the same instance.
    """

    def __init__(self, max_loaded: int = 1, governor: Optional[Governor] = None):
        if max_loaded < 1:
            raise ValueError("max_loaded must be at least 1")
        self.max_loaded = max_loaded
        self.governor = governor if governor is not None else Governor()
        self._pinned: Dict[str, ModelPair] = {}
        self._loaded: "OrderedDict[str, ModelPair]" = OrderedDict()
        self._sizes: Dict[str, int] = {}

    def is_loaded(self, name: str) -> bool:
        return name in self._pinned or name in self._loaded

    def get(self, name: str, pin: bool = False) -> ModelPair:
        if name in self._pinned:
            return self._pinned[name]
        if name in self._loaded:
            self._loaded.move_to_end(name)
            pair = self._loaded[name]
            if pin:
                self._pinned[name] = self._loaded.pop(name)
            return pair

        path = resolve(name, allow_code=config.ALLOW_MODEL_CODE)
        need = estimate_bytes(path)
        if pin:
            # The router must load for anything to work, and it is small.
            pair = _load(path)
            self._pinned[name], self._sizes[name] = pair, need
            return pair

        self.make_room(name, need, take_slot=True)
        pair = _load(path)
        self._loaded[name], self._sizes[name] = pair, need
        return pair

    def make_room(self, name: str, need: int, take_slot: bool = False) -> None:
        """Make sure `need` bytes can load, unloading BoltRoute's own least-recently-used
        models if that helps. Raises NotEnoughMemory, unloading nothing, if it can't fit.
        `take_slot` also frees a slot under `max_loaded` (for models this pool will hold)."""
        freeable = sum(self._sizes.get(n, 0) for n in self._loaded)
        decision = self.governor.check(need, freeable)
        if not decision.ok:
            raise NotEnoughMemory(name, need, decision)
        while take_slot and len(self._loaded) >= self.max_loaded:
            self._evict_oldest()
        while self._loaded and not self.governor.check(need).ok:
            self._evict_oldest()

    def unload_all(self) -> None:
        """Unload every model except pinned ones (the router)."""
        while self._loaded:
            self._evict_oldest()

    def _evict_oldest(self) -> None:
        name, _ = self._loaded.popitem(last=False)
        self._sizes.pop(name, None)
        _free_memory()

    def loaded(self) -> List[str]:
        """Names of models currently in memory, pinned first, then least to most recently used."""
        return list(self._pinned) + list(self._loaded)

    def status(self) -> dict:
        """Loaded models with estimated sizes, plus the Mac's memory state."""
        return {
            "loaded": [
                {"model": n, "estimated_bytes": self._sizes.get(n, 0), "pinned": n in self._pinned}
                for n in self.loaded()
            ],
            "memory": self.governor.snapshot().as_dict(),
        }


def format_chat(tokenizer: Any, messages: List[Dict[str, str]]) -> str:
    """Render messages with the model's chat template, or plain text if it has none."""
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    lines = [f"{m['role'].capitalize()}: {m['content']}" for m in messages]
    return "\n".join(lines) + "\nAssistant:"
