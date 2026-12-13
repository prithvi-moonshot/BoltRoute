# Copyright 2026 Prithvi Rana
# SPDX-License-Identifier: Apache-2.0
"""Finding model files on disk, downloading only when they are missing.

Rules:
- A local folder path is used as is, with no network access.
- A Hugging Face repo ID is loaded from the local cache when a complete copy is
  there. The Hub is contacted only to download a missing or incomplete model.
- `repo@revision` pins an exact commit, tag or branch.
- Python files in model repos are not downloaded or run unless the user opts in
  with BOLTROUTE_ALLOW_MODEL_CODE=1.
"""
import json
from pathlib import Path
from typing import Dict, Optional, Tuple

from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError

# The files mlx-lm needs, minus Python code.
ALLOW_PATTERNS = [
    "*.json",
    "model*.safetensors",
    "tokenizer.model",
    "*.tiktoken",
    "tiktoken.model",
    "*.txt",
    "*.jsonl",
    "*.jinja",
]


class ModelCodeError(RuntimeError):
    """A model asks to run Python code from its repo and the user hasn't allowed it."""


def split_revision(name: str) -> Tuple[str, Optional[str]]:
    """'org/repo@abc123' -> ('org/repo', 'abc123'); 'org/repo' -> ('org/repo', None)."""
    if "@" in name:
        repo, revision = name.rsplit("@", 1)
        return repo, revision or None
    return name, None


def is_complete(path: Path) -> bool:
    """True if the folder has a config and every weight file it needs."""
    if not (path / "config.json").is_file():
        return False
    index = path / "model.safetensors.index.json"
    if index.is_file():
        shards = set(json.loads(index.read_text()).get("weight_map", {}).values())
        return bool(shards) and all((path / s).is_file() for s in shards)
    return any(path.glob("model*.safetensors"))


def resolve(name: str, allow_code: bool = False) -> Path:
    """Return a local folder holding the model, downloading it only if needed."""
    local = Path(name).expanduser()
    if local.exists():
        return local

    repo, revision = split_revision(name)
    patterns = ALLOW_PATTERNS + (["*.py"] if allow_code else [])
    try:
        cached = Path(
            snapshot_download(repo, revision=revision, allow_patterns=patterns, local_files_only=True)
        )
        if is_complete(cached):
            return cached
    except (LocalEntryNotFoundError, FileNotFoundError):
        pass

    downloaded = Path(snapshot_download(repo, revision=revision, allow_patterns=patterns))
    if not is_complete(downloaded):
        raise FileNotFoundError(f"Downloaded {name} but its config or weights are missing")
    return downloaded


def is_cached(name: str, allow_code: bool = False) -> bool:
    """True if the model is already on disk (local folder or complete cached copy). Never uses the network."""
    local = Path(name).expanduser()
    if local.exists():
        return is_complete(local)
    repo, revision = split_revision(name)
    # Ask about the same files resolve() downloads: huggingface_hub 2.x reports a
    # snapshot as incomplete if files outside these patterns (README etc.) are missing.
    patterns = ALLOW_PATTERNS + (["*.py"] if allow_code else [])
    try:
        return is_complete(
            Path(snapshot_download(repo, revision=revision, allow_patterns=patterns, local_files_only=True))
        )
    except (LocalEntryNotFoundError, FileNotFoundError):
        return False


def code_override(path: Path, allow_code: bool = False) -> Dict:
    """mlx-lm config override that stops it from running Python from the model folder.

    mlx-lm executes the file named by `model_file` in config.json. Unless the user
    opted in, refuse such models with a clear message, and pass `model_file: None`
    so the file is never run even if this check is bypassed.
    """
    config_file = path / "config.json"
    model_file = None
    if config_file.is_file():
        model_file = json.loads(config_file.read_text()).get("model_file")
    if model_file and not allow_code:
        raise ModelCodeError(
            f"{path} ships Python code ({model_file}) that would run when the model loads. "
            "BoltRoute doesn't run code from model repos by default. If you trust this "
            "model, set BOLTROUTE_ALLOW_MODEL_CODE=1."
        )
    return {} if allow_code else {"model_file": None}
