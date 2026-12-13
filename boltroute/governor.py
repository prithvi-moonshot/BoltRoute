# Copyright 2026 Prithvi Rana
# SPDX-License-Identifier: Apache-2.0
"""Memory governor: decide whether a model can load without pushing the Mac into swap.

Signals (read without admin rights or extra dependencies):
- the kernel's memory pressure level (normal / warning / critical),
- the kernel's free-memory percentage (what `memory_pressure` reports),
- swap in use,
- MLX's active memory and the GPU's recommended working-set limit.

Policy for loading a model that needs N bytes:
- critical pressure: never load;
- otherwise the load must leave at least the reserve free
  (BOLTROUTE_MIN_FREE_GB, doubled under warning pressure),
- and MLX's memory plus N must stay inside the GPU working-set limit.
"""
import ctypes
import ctypes.util
import sys
from dataclasses import asdict, dataclass
from typing import Callable, Optional

from . import config

GIB = 1024**3
_PRESSURE = {1: "normal", 2: "warning", 4: "critical"}


@dataclass
class MemorySnapshot:
    total: int  # physical memory, bytes
    available: int  # memory the kernel considers free, bytes
    pressure: str  # normal | warning | critical | unknown
    swap_used: int  # bytes
    mlx_active: int  # bytes MLX holds right now
    mlx_limit: int  # GPU recommended working-set size, bytes (0 if unknown)

    def as_dict(self) -> dict:
        return asdict(self)

    def describe(self) -> str:
        return (
            f"{self.available / GIB:.1f} of {self.total / GIB:.0f} GB free, pressure {self.pressure}, "
            f"swap {self.swap_used / GIB:.1f} GB, MLX {self.mlx_active / GIB:.1f} GB"
        )


@dataclass
class Decision:
    ok: bool
    reason: str
    snapshot: MemorySnapshot


# ---- reading macOS memory -------------------------------------------------

_libc = None


def _sysctl(name: str, ctype):
    global _libc
    if _libc is None:
        _libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
    value = ctype()
    size = ctypes.c_size_t(ctypes.sizeof(value))
    if _libc.sysctlbyname(name.encode(), ctypes.byref(value), ctypes.byref(size), None, ctypes.c_size_t(0)) != 0:
        raise OSError(ctypes.get_errno(), f"sysctl {name} failed")
    return value


class _SwapUsage(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_uint64),
        ("avail", ctypes.c_uint64),
        ("used", ctypes.c_uint64),
        ("pagesize", ctypes.c_uint32),
        ("encrypted", ctypes.c_int32),
    ]


def _mlx_memory():
    try:
        import mlx.core as mx

        limit = int(mx.device_info().get("max_recommended_working_set_size", 0))
        return int(mx.get_active_memory()), limit
    except Exception:
        return 0, 0


def read_memory() -> MemorySnapshot:
    """Current memory state. On anything but macOS, reports 'unknown' and never blocks."""
    mlx_active, mlx_limit = _mlx_memory()
    if sys.platform != "darwin":
        return MemorySnapshot(0, 0, "unknown", 0, mlx_active, mlx_limit)
    total = _sysctl("hw.memsize", ctypes.c_uint64).value
    free_pct = _sysctl("kern.memorystatus_level", ctypes.c_int32).value
    level = _sysctl("kern.memorystatus_vm_pressure_level", ctypes.c_int32).value
    try:
        swap_used = _sysctl("vm.swapusage", _SwapUsage).used
    except OSError:
        swap_used = 0
    return MemorySnapshot(
        total=total,
        available=total * free_pct // 100,
        pressure=_PRESSURE.get(level, "unknown"),
        swap_used=swap_used,
        mlx_active=mlx_active,
        mlx_limit=mlx_limit,
    )


# ---- the decision ----------------------------------------------------------


class Governor:
    def __init__(self, min_free_bytes: Optional[int] = None, reader: Callable[[], MemorySnapshot] = read_memory):
        self.min_free = int(config.MIN_FREE_GB * GIB) if min_free_bytes is None else min_free_bytes
        self.reader = reader

    def snapshot(self) -> MemorySnapshot:
        return self.reader()

    def check(self, need: int, freeable: int = 0) -> Decision:
        """Can a model needing `need` bytes load, if BoltRoute first unloads `freeable` bytes of its own models?"""
        snap = self.reader()
        if snap.pressure == "unknown" and snap.total == 0:
            return Decision(True, "memory state unknown on this platform", snap)
        if snap.pressure == "critical":
            return Decision(False, "memory pressure is critical", snap)
        reserve = self.min_free * (2 if snap.pressure == "warning" else 1)
        left = snap.available + freeable - need
        if left < reserve:
            return Decision(
                False,
                f"loading would leave {max(left, 0) / GIB:.1f} GB free; keeping at least {reserve / GIB:.1f} GB "
                f"free ({snap.pressure} pressure)",
                snap,
            )
        if snap.mlx_limit and snap.mlx_active - freeable + need > snap.mlx_limit:
            return Decision(False, f"would exceed the GPU working-set limit of {snap.mlx_limit / GIB:.1f} GB", snap)
        return Decision(True, "fits", snap)


class ModelUnavailable(RuntimeError):
    """A model can't answer right now. `kind` is reported to clients as the fallback reason."""

    kind = "unavailable"

    def __init__(self, message: str, kind: Optional[str] = None):
        super().__init__(message)
        if kind:
            self.kind = kind


class NotEnoughMemory(ModelUnavailable):
    kind = "low-memory"

    def __init__(self, model: str, need: int, decision: Decision):
        self.model, self.need, self.decision = model, need, decision
        RuntimeError.__init__(self, f"Not loading {model} ({need / GIB:.1f} GB): {decision.reason}.")
