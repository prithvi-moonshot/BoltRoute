# Copyright 2026 Prithvi Rana
# SPDX-License-Identifier: Apache-2.0
"""`boltroute models`: list the models you can use, with the name to put in config."""
from typing import Dict, List

from . import config
from .backends import get_backend
from .fetch import is_complete
from .governor import GIB, ModelUnavailable


def _mlx_lm_supports(path) -> bool:
    """True if mlx-lm has an architecture for this model (skips e.g. embedding models)."""
    import importlib.util
    import json

    try:
        model_type = json.loads((path / "config.json").read_text()).get("model_type", "")
        return bool(model_type) and importlib.util.find_spec(f"mlx_lm.models.{model_type}") is not None
    except Exception:
        return False


def mlx_models() -> List[dict]:
    """MLX models already in the Hugging Face cache (read from disk only)."""
    from huggingface_hub import scan_cache_dir

    out = []
    try:
        cache = scan_cache_dir()
    except Exception:
        return out
    for repo in cache.repos:
        if repo.repo_type != "model":
            continue
        for rev in repo.revisions:
            if is_complete(rev.snapshot_path) and _mlx_lm_supports(rev.snapshot_path):
                out.append({
                    "use_as": f"{repo.repo_id}@{rev.commit_hash}",
                    "label": repo.repo_id,
                    "size_gb": round(rev.size_on_disk / GIB, 2),
                    "loaded": None,
                    "note": "",
                })
                break
    return out


def backend_models(kind: str) -> Dict[str, object]:
    try:
        models = get_backend(kind).models()
    except ModelUnavailable as e:
        return {"error": str(e)}
    rows = []
    for name, info in sorted(models.items()):
        rows.append({
            "use_as": f"{kind}:{name}",
            "label": name,
            "size_gb": round(info.size / GIB, 2) if info.size else None,
            "loaded": info.loaded,
            "note": "" if info.local else "cloud model: not usable (BoltRoute is local-only)",
        })
    return {"models": rows}


def current_experts() -> Dict[str, str]:
    return {
        "router": config.ROUTER_MODEL,
        "coding": config.CODER_MODEL,
        "math": config.MATH_MODEL,
        "default": config.DEFAULT_MODEL,
    }


def report() -> str:
    lines = ["Models BoltRoute can use. Set an expert with, for example:",
             "  BOLTROUTE_CODER_MODEL=ollama:qwen2.5-coder:1.5b boltroute serve", ""]
    sections = [("MLX (run by BoltRoute)", {"models": mlx_models()}),
                (f"Ollama ({config.OLLAMA_URL})", backend_models("ollama")),
                (f"LM Studio ({config.LMSTUDIO_URL})", backend_models("lmstudio"))]
    for title, data in sections:
        lines.append(title)
        if "error" in data:
            lines.append(f"  not available: {data['error']}")
        elif not data["models"]:
            lines.append("  none found")
        for m in data.get("models", []):
            size = f"{m['size_gb']:.1f} GB" if m["size_gb"] else "?"
            loaded = " (loaded)" if m["loaded"] else ""
            note = f"  [{m['note']}]" if m["note"] else ""
            lines.append(f"  {m['use_as']}  {size}{loaded}{note}")
        lines.append("")
    lines.append("Current experts:")
    for role, name in current_experts().items():
        lines.append(f"  {role:<8} {name}")
    return "\n".join(lines)
