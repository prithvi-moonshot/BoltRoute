# Copyright 2026 Prithvi Rana
# SPDX-License-Identifier: Apache-2.0
import pytest

from boltroute.memory import Memory


def test_add_edit_delete():
    m = Memory()
    m.add_fact("name", "Alice")
    assert m.get_all() == {"name": "Alice"}
    m.edit_fact("name", "Bob")
    assert m.get_all()["name"] == "Bob"
    with pytest.raises(KeyError):
        m.edit_fact("missing", "x")
    m.delete_fact("name")
    assert m.get_all() == {}
