# Copyright 2026 Prithvi Rana
# SPDX-License-Identifier: Apache-2.0
"""Configuration for BoltRoute.

Every value can be overridden with an environment variable. Model choices can
also be saved in ~/.boltroute/config.json by `boltroute init`; environment
variables win over the file. A model value is a
local folder path, a Hugging Face repo ID, or `repo@revision` to pin an exact
commit. Models download on first use and load from the local cache afterwards.

The defaults are 4-bit MLX conversions of Qwen2.5 models (all Apache-2.0),
pinned to the commits BoltRoute was tested with, so an upstream change never
reaches you without a BoltRoute release.
"""
import json
import os

# Saved settings from `boltroute init`. Environment variables override this file.
CONFIG_FILE = os.path.expanduser(os.getenv("BOLTROUTE_CONFIG", "~/.boltroute/config.json"))


def _load_file() -> dict:
    try:
        with open(CONFIG_FILE) as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


_FILE = _load_file()


def _setting(env: str, key: str, default: str) -> str:
    return os.getenv(env) or _FILE.get(key) or default


# Small model that classifies each query. Stays loaded.
ROUTER_MODEL = _setting(
    "BOLTROUTE_ROUTER_MODEL",
    "router_model",
    "mlx-community/Qwen2.5-0.5B-Instruct-4bit@a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3",
)

# Expert models, loaded only when a query is routed to them.
DEFAULT_MODEL = _setting(
    "BOLTROUTE_DEFAULT_MODEL",
    "default_model",
    "mlx-community/Qwen2.5-1.5B-Instruct-4bit@8b403126fc14f14cfc99bb4cfa72ecbc129ea677",
)
CODER_MODEL = _setting(
    "BOLTROUTE_CODER_MODEL",
    "coder_model",
    "mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit@b3252a2f97102b1fb1571fec2c9b27219a8536be",
)
MATH_MODEL = _setting(
    "BOLTROUTE_MATH_MODEL",
    "math_model",
    "mlx-community/Qwen2.5-Math-1.5B-Instruct-4bit@ab004e134e47042c3db99d1721371626b520ac73",
)

# How many expert models may stay in memory at once (the router is not counted).
MAX_LOADED_EXPERTS = int(os.getenv("BOLTROUTE_MAX_LOADED_EXPERTS", "1"))

# Memory to keep free for macOS and your other apps when loading a model (GB).
# Doubled while the system reports memory pressure "warning"; at "critical",
# no new model loads and an already-loaded one answers instead.
MIN_FREE_GB = float(os.getenv("BOLTROUTE_MIN_FREE_GB", "2"))

# Maximum tokens an expert generates per answer.
MAX_TOKENS = int(os.getenv("BOLTROUTE_MAX_TOKENS", "512"))

# Messages whose closest intent scores below this are unlike every routing
# example (e.g. "lol", "double it") and go to the general model.
MIN_ROUTE_SCORE = float(os.getenv("BOLTROUTE_MIN_ROUTE_SCORE", "0.4"))

# Where your routing corrections are kept (on this Mac only).
FEEDBACK_FILE = os.getenv("BOLTROUTE_FEEDBACK_FILE", "~/.boltroute/feedback.jsonl")

# Ollama and LM Studio, for experts named "ollama:<model>" or "lmstudio:<model>".
# Must be on this Mac (localhost); BoltRoute refuses other addresses.
OLLAMA_URL = os.getenv("BOLTROUTE_OLLAMA_URL", "http://127.0.0.1:11434")
LMSTUDIO_URL = os.getenv("BOLTROUTE_LMSTUDIO_URL", "http://127.0.0.1:1234")
LMSTUDIO_API_KEY = os.getenv("BOLTROUTE_LMSTUDIO_API_KEY")

# Allow models to run Python code shipped in their repo. Off by default: only
# turn it on for a model you trust.
ALLOW_MODEL_CODE = os.getenv("BOLTROUTE_ALLOW_MODEL_CODE") == "1"
