# Copyright 2026 Prithvi Rana
# SPDX-License-Identifier: Apache-2.0
"""Simple in-memory storage of user facts."""
from typing import Dict

class Memory:
    def __init__(self):
        self._store: Dict[str, str] = {}

    def add_fact(self, key: str, value: str) -> None:
        self._store[key] = value

    def edit_fact(self, key: str, value: str) -> None:
        if key not in self._store:
            raise KeyError(f"No such fact: {key}")
        self._store[key] = value

    def delete_fact(self, key: str) -> None:
        if key in self._store:
            del self._store[key]

    def get_all(self) -> Dict[str, str]:
        return dict(self._store)

    def __repr__(self):
        return f"Memory({self._store!r})"
