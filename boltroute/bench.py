# Copyright 2026 Prithvi Rana
# SPDX-License-Identifier: Apache-2.0
"""`boltroute bench`: measure BoltRoute on this Mac.

Measures:
- routing: accuracy on bundled labeled messages, and time per routing decision;
- for each expert model that is downloaded: load time, memory used once loaded,
  time to first token, prompt and generation speed, and peak memory while answering;
- the full `auto` path: from a message to the first token, including routing.

Does not measure (yet): answer quality, and energy (reading power on macOS needs
admin rights). The report says so. Models that aren't downloaded are skipped
unless you pass --download.
"""
import gc
import json
import platform
import statistics
import sys
import time
from collections import Counter
from importlib import metadata
from typing import Callable, Dict, List, Optional

from . import __version__, config
from .bench_data import ROUTING_CASES, SPEED_PROMPTS
from .experts import Expert, default_experts
from .fetch import is_cached
from .governor import GIB, ModelUnavailable, NotEnoughMemory, read_memory
from .models import ModelPool
from .router import Router

NOT_MEASURED = ["answer quality", "energy (macOS power readings need admin rights)"]


def _mlx():
    import mlx.core as mx

    return mx


def _version(pkg: str) -> str:
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return "unknown"


def _chip() -> str:
    try:
        from .governor import _sysctl
        import ctypes

        buf = _sysctl("machdep.cpu.brand_string", ctypes.c_char * 128)
        return bytes(buf).split(b"\0", 1)[0].decode() or "unknown"
    except Exception:
        return platform.processor() or "unknown"


def system_info() -> dict:
    mem = read_memory()
    return {
        "chip": _chip(),
        "memory_gb": round(mem.total / GIB, 1),
        "macos": platform.mac_ver()[0] or platform.platform(),
        "python": platform.python_version(),
        "boltroute": __version__,
        "mlx": _version("mlx"),
        "mlx_lm": _version("mlx-lm"),
        "memory_at_start": {
            "free_gb": round(mem.available / GIB, 1),
            "pressure": mem.pressure,
            "swap_used_gb": round(mem.swap_used / GIB, 1),
        },
    }


def _ms(seconds: float) -> float:
    return round(seconds * 1000, 1)


def bench_routing(router: Router, cases=ROUTING_CASES) -> dict:
    times, misses = [], []
    by_kind: Dict[str, Counter] = {}
    decided_by: Counter = Counter()
    for text, expected, kind in cases:
        start = time.perf_counter()
        route = router.route(text)
        times.append(time.perf_counter() - start)
        got = route.intent
        decided_by[route.decided_by] += 1
        tally = by_kind.setdefault(kind, Counter())
        tally["total"] += 1
        if got == expected:
            tally["correct"] += 1
        else:
            misses.append({"message": text, "expected": expected, "got": got})
    times.sort()
    correct = sum(t["correct"] for t in by_kind.values())
    return {
        "correct": correct,
        "total": len(cases),
        "accuracy": round(correct / len(cases), 3) if cases else None,
        "by_kind": {k: {"correct": v["correct"], "total": v["total"]} for k, v in by_kind.items()},
        "median_ms": _ms(statistics.median(times)) if times else None,
        "p95_ms": _ms(times[min(len(times) - 1, int(len(times) * 0.95))]) if times else None,
        "misses": misses,
        "decided_by": dict(decided_by),
    }


def _answer(expert: Expert, prompt: str, max_tokens: int) -> dict:
    """Stream one answer and time it."""
    start = time.perf_counter()
    first = None
    last = None
    for r in expert.stream_chat([{"role": "user", "content": prompt}], max_tokens=max_tokens):
        if first is None:
            first = time.perf_counter() - start
        last = r
    total = time.perf_counter() - start
    generated = getattr(last, "generation_tokens", 0)
    gen_tps = getattr(last, "generation_tps", None)
    if gen_tps is None:  # Ollama / LM Studio: compute from timing
        gen_time = total - (first or 0)
        gen_tps = (generated - 1) / gen_time if generated > 1 and gen_time > 0 else 0.0
    peak = getattr(last, "peak_memory", None)
    return {
        "first_token_ms": _ms(first if first is not None else total),
        "total_ms": _ms(total),
        "prompt_tokens": getattr(last, "prompt_tokens", 0),
        "generated_tokens": generated,
        "prompt_tps": round(getattr(last, "prompt_tps", 0.0), 1),
        "generation_tps": round(gen_tps, 1),
        "peak_gb": round(peak, 2) if peak is not None else None,
    }


def bench_external(expert: Expert, prompts: List[str], max_tokens: int) -> dict:
    """Time an Ollama / LM Studio expert. The app manages its memory, so only speed is measured;
    'load_s' is the first request, which includes the app loading the model if it wasn't loaded."""
    try:
        expert.ensure_ready()
    except ModelUnavailable as e:
        return {"model": expert.model_name, "skipped": str(e)}
    start = time.perf_counter()
    _answer(expert, "Hi", 4)
    load_s = time.perf_counter() - start
    runs = [_answer(expert, p, max_tokens) for p in prompts]
    return {
        "model": expert.model_name,
        "backend": expert.backend_kind,
        "load_s": round(load_s, 2),
        "memory_gb": None,
        "first_token_ms": statistics.median(r["first_token_ms"] for r in runs),
        "generation_tps": round(statistics.median(r["generation_tps"] for r in runs), 1),
        "prompt_tps": None,
        "peak_gb": None,
        "runs": runs,
    }


def bench_model(pool: ModelPool, expert: Expert, prompts: List[str], max_tokens: int) -> dict:
    """Load one expert from scratch and time its answers."""
    if expert.external:
        pool.unload_all()
        return bench_external(expert, prompts, max_tokens)
    mx = _mlx()
    pool.unload_all()
    gc.collect()
    mx.clear_cache()
    baseline = mx.get_active_memory()
    start = time.perf_counter()
    try:
        pool.get(expert.model_name)
    except NotEnoughMemory as e:
        return {"model": expert.model_name, "skipped": f"not enough memory: {e.decision.reason}"}
    load_s = time.perf_counter() - start
    loaded_gb = (mx.get_active_memory() - baseline) / GIB
    _answer(expert, "Hi", 4)  # warm-up: first generation compiles kernels
    runs = [_answer(expert, p, max_tokens) for p in prompts]
    return {
        "model": expert.model_name,
        "load_s": round(load_s, 2),
        "memory_gb": round(loaded_gb, 2),
        "first_token_ms": statistics.median(r["first_token_ms"] for r in runs),
        "generation_tps": round(statistics.median(r["generation_tps"] for r in runs), 1),
        "prompt_tps": round(statistics.median(r["prompt_tps"] for r in runs), 1),
        "peak_gb": max(r["peak_gb"] for r in runs),
        "runs": runs,
    }


def bench_auto(router: Router, experts: Dict[str, Expert], max_tokens: int, result_models: Optional[dict] = None) -> dict:
    """Message -> routing -> first token, with the chosen expert already loaded."""
    results = []
    result_models = result_models or {}
    for intent, prompts in SPEED_PROMPTS.items():
        expert = experts[intent]
        if not expert.external and not expert.pool.is_loaded(expert.model_name):
            continue  # MLX expert that wasn't measured (e.g. not downloaded)
        if expert.external and "load_s" not in result_models.get(intent, {}):
            continue  # Ollama / LM Studio expert that was skipped
        text = prompts[0]
        start = time.perf_counter()
        chosen = experts.get(router.classify(text), experts["default"])
        route_ms = _ms(time.perf_counter() - start)
        if chosen is not expert:
            results.append({"intent": intent, "routed_to": chosen.name, "note": "routed elsewhere; not timed"})
            continue
        first = None
        for _ in chosen.stream_chat([{"role": "user", "content": text}], max_tokens=max_tokens):
            first = time.perf_counter() - start
            break
        results.append({"intent": intent, "route_ms": route_ms, "first_token_ms": _ms(first or 0)})
    return {"runs": results}


def run(download: bool = False, max_tokens: int = 128, log: Callable[[str], None] = print) -> dict:
    result = {"system": system_info(), "not_measured": NOT_MEASURED}
    log(f"BoltRoute bench on {result['system']['chip']}, {result['system']['memory_gb']:.0f} GB, macOS {result['system']['macos']}")
    m = result["system"]["memory_at_start"]
    log(f"Memory at start: {m['free_gb']} GB free, pressure {m['pressure']}, swap {m['swap_used_gb']} GB")

    if not download and not is_cached(config.ROUTER_MODEL):
        raise SystemExit("The router model isn't downloaded. Run `boltroute bench --download`, or `boltroute` once.")
    pool = ModelPool(max_loaded=1)
    log("Routing...")
    start = time.perf_counter()
    router = Router(pool)  # built-in examples only: your corrections would make results incomparable
    router_ready_s = time.perf_counter() - start
    result["routing"] = bench_routing(router)
    result["routing"]["router_ready_s"] = round(router_ready_s, 2)
    experts = default_experts(pool)

    result["models"] = {}
    measured_names = {}
    for intent, expert in experts.items():
        name = expert.model_name
        if name in measured_names:
            result["models"][intent] = {"model": name, "same_as": measured_names[name]}
            continue
        if not expert.external and not download and not is_cached(name):
            result["models"][intent] = {"model": name, "skipped": "not downloaded (use --download)"}
            log(f"{intent}: skipped, not downloaded")
            continue
        log(f"{intent}: loading and timing {name.split('@')[0]}...")
        result["models"][intent] = bench_model(pool, expert, SPEED_PROMPTS[intent], max_tokens)
        measured_names[name] = intent

    # Leave the last measured expert loaded and time the full auto path for it.
    result["auto"] = bench_auto(router, experts, max_tokens, result["models"])
    return result


def _gb(value, width=9) -> str:
    return f"{value:.2f}GB".rjust(width) if value is not None else "-".rjust(width)


def format_report(r: dict) -> str:
    s, rt = r["system"], r["routing"]
    out = [
        "",
        f"BoltRoute {s['boltroute']} on {s['chip']} ({s['memory_gb']:.0f} GB), macOS {s['macos']}, MLX {s['mlx']}",
        f"Memory at start: {s['memory_at_start']['free_gb']} GB free, pressure {s['memory_at_start']['pressure']}, "
        f"swap {s['memory_at_start']['swap_used_gb']} GB",
        "",
        f"Routing: {rt['correct']}/{rt['total']} correct ("
        + ", ".join(f"{k} {v['correct']}/{v['total']}" for k, v in rt["by_kind"].items())
        + f"), median {rt['median_ms']} ms, p95 {rt['p95_ms']} ms; router ready in {rt['router_ready_s']} s"
        + (f"; {rt['decided_by']['low-confidence']} sent to the general model as low-confidence"
           if rt.get("decided_by", {}).get("low-confidence") else ""),
        "",
        f"{'Expert':<9}{'Model':<34}{'Load':>7}{'Memory':>9}{'1st token':>11}{'Gen tok/s':>11}{'Peak':>8}",
    ]
    for intent, m in r["models"].items():
        model = m["model"].split("@")[0].split("/")[-1][:32]
        if "skipped" in m:
            out.append(f"{intent:<9}{model:<34}  skipped: {m['skipped']}")
        elif "same_as" in m:
            out.append(f"{intent:<9}{model:<34}  same model as {m['same_as']}")
        else:
            out.append(
                f"{intent:<9}{model:<34}{m['load_s']:>6.2f}s{_gb(m['memory_gb'])}{m['first_token_ms']:>9.0f}ms"
                f"{m['generation_tps']:>11.1f}{_gb(m['peak_gb'], 8)}"
                + (f"  ({m['backend']} manages its memory)" if m.get("backend") else "")
            )
    autos = [a for a in r["auto"]["runs"] if "first_token_ms" in a]
    if autos:
        out += ["", "Auto (message to first token, model already loaded): " + ", ".join(
            f"{a['intent']} {a['first_token_ms']:.0f} ms (routing {a['route_ms']:.0f} ms)" for a in autos)]
    out += [
        "",
        "Load time depends on whether macOS still has the model files cached; the first run after a restart is slower.",
        "Not measured: " + "; ".join(r["not_measured"]) + ".",
    ]
    if rt["misses"]:
        out.append("Routing misses: " + "; ".join(f"\"{m['message'][:40]}\" -> {m['got']} (expected {m['expected']})" for m in rt["misses"]))
    return "\n".join(out)


def main(download: bool, max_tokens: int, json_path: Optional[str]) -> None:
    result = run(download=download, max_tokens=max_tokens, log=lambda msg: print(msg, file=sys.stderr, flush=True))
    print(format_report(result))
    if json_path:
        with open(json_path, "w") as f:
            json.dump(result, f, indent=2)
        print(f"\nFull results saved to {json_path}")
