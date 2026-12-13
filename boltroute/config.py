# Copyright 2026 Prithvi Rana
# SPDX-License-Identifier: Apache-2.0
"""Configuration for BoltRoute.

Every value can be overridden with an environment variable. Model values are
Hugging Face repo IDs (downloaded by mlx-lm on first use) or local paths.
The defaults are 4-bit MLX conversions of Qwen2.5 models, all Apache-2.0.
"""
import os

# Small model that classifies each query. Stays loaded.
ROUTER_MODEL = os.getenv("BOLTROUTE_ROUTER_MODEL", "mlx-community/Qwen2.5-0.5B-Instruct-4bit")

# Expert models, loaded only when a query is routed to them.
DEFAULT_MODEL = os.getenv("BOLTROUTE_DEFAULT_MODEL", "mlx-community/Qwen2.5-1.5B-Instruct-4bit")
CODER_MODEL = os.getenv("BOLTROUTE_CODER_MODEL", "mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit")
MATH_MODEL = os.getenv("BOLTROUTE_MATH_MODEL", "mlx-community/Qwen2.5-Math-1.5B-Instruct-4bit")

# How many expert models may stay in memory at once (the router is not counted).
MAX_LOADED_EXPERTS = int(os.getenv("BOLTROUTE_MAX_LOADED_EXPERTS", "1"))

# Maximum tokens an expert generates per answer.
MAX_TOKENS = int(os.getenv("BOLTROUTE_MAX_TOKENS", "512"))
