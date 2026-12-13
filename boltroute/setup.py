# Copyright 2026 Prithvi Rana
# SPDX-License-Identifier: Apache-2.0
"""`boltroute init`: pick models that fit this Mac, download them, save the choice."""
import json
import os
import sys
from typing import Callable, Dict, List, Optional

from . import config
from .fetch import is_cached, resolve
from .governor import GIB, read_memory

ROUTER = ("router_model", "mlx-community/Qwen2.5-0.5B-Instruct-4bit@a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3", 0.29)

# role key -> (model, weights download size in GB). All Apache-2.0, no Python files,
# pinned to the commits checked when these packs were chosen.
PACKS: Dict[str, dict] = {
    "standard": {
        "about": "1.5B experts, about 1.2 GB each in memory. For any Apple Silicon Mac.",
        "tested": True,
        "models": [
            ROUTER,
            ("coder_model", "mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit@b3252a2f97102b1fb1571fec2c9b27219a8536be", 0.88),
            ("math_model", "mlx-community/Qwen2.5-Math-1.5B-Instruct-4bit@ab004e134e47042c3db99d1721371626b520ac73", 0.88),
            ("default_model", "mlx-community/Qwen2.5-1.5B-Instruct-4bit@8b403126fc14f14cfc99bb4cfa72ecbc129ea677", 0.88),
        ],
    },
    "large": {
        "about": "7B experts, about 5 GB each in memory. For Macs with 24 GB or more.",
        "tested": False,
        "models": [
            ROUTER,
            ("coder_model", "mlx-community/Qwen2.5-Coder-7B-Instruct-4bit@019cc73c45c770444708a6dd8690c66243cc5c80", 4.28),
            ("math_model", "mlx-community/Qwen2.5-Math-7B-Instruct-4bit@b144b9b952f8aa481cadb47e2eb6151d18a4de55", 4.28),
            ("default_model", "mlx-community/Qwen2.5-7B-Instruct-4bit@c26a38f6a37d0a51b4e9a1eb3026530fa35d9fed", 4.28),
        ],
    },
}
ROLE_NAMES = {"router_model": "router", "coder_model": "coding", "math_model": "math", "default_model": "general"}
ENV_FOR = {"router_model": "BOLTROUTE_ROUTER_MODEL", "coder_model": "BOLTROUTE_CODER_MODEL",
           "math_model": "BOLTROUTE_MATH_MODEL", "default_model": "BOLTROUTE_DEFAULT_MODEL"}


def recommend(total_bytes: int) -> str:
    return "large" if total_bytes >= 24 * GIB else "standard"


def plan(pack: str) -> List[dict]:
    return [
        {"role": key, "model": model, "gb": gb, "cached": is_cached(model)}
        for key, model, gb in PACKS[pack]["models"]
    ]


def save(pack: str, path: Optional[str] = None) -> str:
    path = os.path.expanduser(path or config.CONFIG_FILE)
    existing = {}
    try:
        with open(path) as f:
            existing = json.load(f)
    except (OSError, ValueError):
        pass
    existing.update({key: model for key, model, _ in PACKS[pack]["models"]})
    existing["pack"] = pack
    os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
    tmp = path + ".tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(existing, f, indent=2)
    os.replace(tmp, path)
    return path


def run(
    pack: Optional[str] = None,
    yes: bool = False,
    ask: Callable[[str], str] = input,
    out: Callable[[str], None] = print,
    interactive: Optional[bool] = None,
) -> int:
    total = read_memory().total
    recommended = recommend(total)
    pack = pack or recommended
    rows = plan(pack)
    missing = [r for r in rows if not r["cached"]]
    need_gb = sum(r["gb"] for r in missing)

    out(f"This Mac has {total / GIB:.0f} GB of memory. Recommended model set: {recommended}.")
    out(f"Using the {pack} set: {PACKS[pack]['about']}")
    if not PACKS[pack]["tested"]:
        out("Note: this set hasn't been tested by the BoltRoute author yet.")
    out("")
    for r in rows:
        state = "downloaded" if r["cached"] else f"{r['gb']:.2f} GB to download"
        out(f"  {ROLE_NAMES[r['role']]:<8} {r['model'].split('@')[0]}  ({state})")
    out("  All Apache-2.0, from Hugging Face. BoltRoute never downloads or runs Python code from model repos.")
    out("")

    overridden = [ENV_FOR[r["role"]] for r in rows if os.getenv(ENV_FOR[r["role"]])]
    if overridden:
        out(f"Heads up: {', '.join(overridden)} {'is' if len(overridden) == 1 else 'are'} set and will still override this choice.")

    if missing and not yes:
        if interactive is None:
            interactive = sys.stdin.isatty()
        if not interactive:
            out(f"Nothing downloaded. To download {need_gb:.1f} GB and save this choice, run: boltroute init --yes")
            return 1
        if ask(f"Download {need_gb:.1f} GB now? [y/N] ").strip().lower() not in ("y", "yes"):
            out("Nothing downloaded or saved.")
            return 1

    for r in missing:
        out(f"Downloading {r['model'].split('@')[0]}...")
        resolve(r["model"])
    path = save(pack)
    out(f"Saved to {path}. Start with: boltroute  (terminal chat)  or  boltroute serve  (API)")
    return 0
