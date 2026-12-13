# Copyright 2026 Prithvi Rana
# SPDX-License-Identifier: Apache-2.0
"""Ollama and LM Studio as backends, so BoltRoute can route to models you already have.

A model is named with a prefix:
  ollama:qwen2.5-coder:1.5b      a model you've pulled in Ollama
  lmstudio:qwen2.5-7b-instruct   a model you've downloaded in LM Studio
Anything else is an MLX model that BoltRoute runs itself.

Local only:
- backend addresses must be on this Mac (localhost / loopback);
- Ollama "cloud" models, which run on Ollama's servers, are refused.

Both apps load models themselves when a request names one. Before asking for a
model that isn't loaded yet, BoltRoute runs the memory governor using the model's
size on disk, and can unload its own MLX experts to make room.
"""
import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Tuple
from urllib.parse import urlparse

from . import config
from .governor import ModelUnavailable
from .net import is_loopback

PREFIXES = {"ollama": "ollama:", "lmstudio": "lmstudio:"}


@dataclass
class Piece:
    """One piece of a streamed answer (same fields BoltRoute reads from mlx-lm)."""

    text: str
    finish_reason: Optional[str] = None
    prompt_tokens: int = 0
    generation_tokens: int = 0


@dataclass
class ModelInfo:
    name: str
    size: int  # bytes on disk (0 if unknown)
    loaded: bool
    local: bool = True


def split_spec(spec: str) -> Tuple[Optional[str], str]:
    """'ollama:llama3.2:3b' -> ('ollama', 'llama3.2:3b'); an MLX name -> (None, name)."""
    for backend, prefix in PREFIXES.items():
        if spec.startswith(prefix):
            return backend, spec[len(prefix):]
    return None, spec


def require_local(url: str) -> str:
    host = urlparse(url).hostname or ""
    if not is_loopback(host):
        raise ValueError(f"{url} isn't on this Mac. BoltRoute only uses backends on localhost.")
    return url.rstrip("/")


class HTTPBackend:
    label = "backend"

    def __init__(self, base_url: str, api_key: Optional[str] = None, timeout: float = 600):
        self.base_url = require_local(base_url)
        self.api_key = api_key
        self.timeout = timeout

    # ---- HTTP ----
    def _request(self, path: str, body: Optional[dict] = None):
        headers = {"Content-Type": "application/json"} if body is not None else {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base_url + path, data=data, headers=headers)
        try:
            return urllib.request.urlopen(req, timeout=self.timeout)
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:200]
            raise ModelUnavailable(f"{self.label} returned an error ({e.code}): {detail}", "backend-error")
        except (urllib.error.URLError, OSError):
            raise ModelUnavailable(
                f"Can't reach {self.label} at {self.base_url}. Is it running?", "backend-unavailable"
            )

    def _get_json(self, path: str) -> dict:
        with self._request(path) as r:
            return json.loads(r.read() or b"{}")

    # ---- models ----
    def models(self) -> Dict[str, ModelInfo]:
        raise NotImplementedError

    def find(self, model: str) -> ModelInfo:
        raise NotImplementedError

    # ---- chat (OpenAI-compatible, which both apps serve) ----
    def stream_chat(
        self, model: str, messages: List[Dict[str, str]], max_tokens: int, temperature: float, top_p: float
    ) -> Iterator[Piece]:
        body = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if top_p:
            body["top_p"] = top_p
        finish, prompt_tokens, completion_tokens, pieces = "stop", 0, 0, 0
        with self._request("/v1/chat/completions", body) as r:
            for raw in r:
                line = raw.decode(errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                chunk = json.loads(payload)
                usage = chunk.get("usage") or {}
                prompt_tokens = usage.get("prompt_tokens", prompt_tokens)
                completion_tokens = usage.get("completion_tokens", completion_tokens)
                for choice in chunk.get("choices") or []:
                    text = (choice.get("delta") or {}).get("content") or ""
                    if text:
                        pieces += 1
                        yield Piece(text, None, prompt_tokens, completion_tokens or pieces)
                    if choice.get("finish_reason"):
                        finish = choice["finish_reason"]
        # LM Studio may not report usage when streaming; fall back to counting pieces.
        yield Piece("", finish, prompt_tokens, completion_tokens or pieces)


class OllamaBackend(HTTPBackend):
    label = "Ollama"

    def models(self) -> Dict[str, ModelInfo]:
        loaded = {m.get("name") for m in self._get_json("/api/ps").get("models", [])}
        out = {}
        for m in self._get_json("/api/tags").get("models", []):
            name = m.get("name") or m.get("model")
            remote = bool(m.get("remote_host") or m.get("remote_model")) or name.endswith(":cloud") or "-cloud" in name
            out[name] = ModelInfo(name, int(m.get("size") or 0), name in loaded, local=not remote)
        return out

    def find(self, model: str) -> ModelInfo:
        models = self.models()
        info = models.get(model) or models.get(f"{model}:latest")
        if info is None:
            raise ModelUnavailable(f"{model} isn't in Ollama. Get it with: ollama pull {model}", "model-missing")
        if not info.local:
            raise ModelUnavailable(
                f"{model} runs in Ollama's cloud, not on this Mac. BoltRoute only uses local models.", "not-local"
            )
        return info


class LMStudioBackend(HTTPBackend):
    label = "LM Studio"

    def models(self) -> Dict[str, ModelInfo]:
        out = {}
        for m in self._get_json("/api/v1/models").get("models", []):
            if m.get("type", "llm") != "llm":
                continue
            key = m.get("key")
            if key:
                out[key] = ModelInfo(key, int(m.get("size_bytes") or 0), bool(m.get("loaded_instances")))
        return out

    def find(self, model: str) -> ModelInfo:
        info = self.models().get(model)
        if info is None:
            raise ModelUnavailable(f"{model} isn't downloaded in LM Studio.", "model-missing")
        return info


_backends: Dict[str, HTTPBackend] = {}


def get_backend(kind: str) -> HTTPBackend:
    """The shared client for 'ollama' or 'lmstudio', built from config on first use."""
    if kind not in _backends:
        if kind == "ollama":
            _backends[kind] = OllamaBackend(config.OLLAMA_URL)
        elif kind == "lmstudio":
            _backends[kind] = LMStudioBackend(config.LMSTUDIO_URL, config.LMSTUDIO_API_KEY)
        else:
            raise ValueError(f"Unknown backend {kind}")
    return _backends[kind]


def reset_backends() -> None:
    _backends.clear()
