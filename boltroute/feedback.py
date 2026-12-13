# Copyright 2026 Prithvi Rana
# SPDX-License-Identifier: Apache-2.0
"""Routing corrections you give BoltRoute, kept on this Mac.

Stored as JSON lines in ~/.boltroute/feedback.jsonl (BOLTROUTE_FEEDBACK_FILE to
change), readable only by you. A message is stored only when you correct the
router: with /wrong in the terminal chat, POST /v1/boltroute/feedback, or
`boltroute feedback add`. `boltroute feedback clear` deletes the file.
"""
import json
import os
import time
from pathlib import Path
from typing import List, Optional, Tuple

from . import config

MAX_MESSAGE_CHARS = 2000


class FeedbackStore:
    def __init__(self, path: Optional[str] = None):
        self.path = Path(path or config.FEEDBACK_FILE).expanduser()

    def load(self) -> List[Tuple[str, str]]:
        """(message, correct intent) pairs, oldest first."""
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text().splitlines():
            try:
                entry = json.loads(line)
                out.append((entry["message"], entry["intent"]))
            except (json.JSONDecodeError, KeyError, TypeError):
                continue  # skip a damaged line rather than fail
        return out

    def add(self, message: str, intent: str) -> None:
        message = message.strip()[:MAX_MESSAGE_CHARS]
        if not message:
            raise ValueError("Empty message.")
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(fd, "a") as f:
            f.write(json.dumps({"message": message, "intent": intent, "time": int(time.time())}) + "\n")

    def clear(self) -> int:
        """Delete all corrections. Returns how many there were."""
        count = len(self.load())
        if self.path.exists():
            self.path.unlink()
        return count
