# Copyright 2026 Prithvi Rana
# SPDX-License-Identifier: Apache-2.0
"""Network helpers."""
import ipaddress


def is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False
