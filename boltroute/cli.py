# Copyright 2026 Prithvi Rana
# SPDX-License-Identifier: Apache-2.0
"""Command line: `boltroute` (interactive chat) and `boltroute serve` (API server)."""
import argparse
import os
from typing import List, Optional

from . import __version__, config
from .experts import default_experts, ready_expert
from .feedback import FeedbackStore
from .governor import GIB
from .memory import Memory
from .models import ModelPool
from .router import Router

HELP = """Commands:
  /add key value    save a fact about yourself
  /edit key value   change a saved fact
  /del key          delete a saved fact
  /mem              show saved facts
  /models           show loaded models and your Mac's memory
  /wrong intent     the last message should have gone to this intent (coding, math, default);
                    BoltRoute remembers and routes similar messages that way
  /exit             quit"""


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(prog="boltroute", description="Local-first LLM router for Apple Silicon.")
    parser.add_argument("--version", action="version", version=f"boltroute {__version__}")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("chat", help="interactive chat in the terminal (the default)")
    init_p = sub.add_parser("init", help="pick models that fit this Mac, download them, save the choice")
    init_p.add_argument("--pack", choices=["standard", "large"], help="model set (default: recommended for this Mac)")
    init_p.add_argument("--yes", action="store_true", help="download without asking")
    serve_p = sub.add_parser("serve", help="run an OpenAI-compatible API server")
    serve_p.add_argument("--host", default=os.getenv("BOLTROUTE_HOST", "127.0.0.1"),
                         help="address to listen on (default 127.0.0.1, this Mac only)")
    serve_p.add_argument("--port", type=int, default=int(os.getenv("BOLTROUTE_PORT", "8484")),
                         help="port to listen on (default 8484)")
    serve_p.add_argument("--api-key", default=os.getenv("BOLTROUTE_API_KEY"),
                         help="require this key as 'Authorization: Bearer <key>' (required off localhost)")
    bench_p = sub.add_parser("bench", help="measure routing, load time, speed and memory on this Mac")
    bench_p.add_argument("--json", metavar="PATH", help="also save full results as JSON")
    bench_p.add_argument("--max-tokens", type=int, default=128, help="tokens per timed answer (default 128)")
    bench_p.add_argument("--download", action="store_true",
                         help="download models that aren't on disk yet (otherwise they're skipped)")
    sub.add_parser("models", help="list models you can use from MLX, Ollama and LM Studio")
    fb = sub.add_parser("feedback", help="see, add or clear your routing corrections")
    fb_sub = fb.add_subparsers(dest="action", required=True)
    fb_sub.add_parser("list", help="show your corrections")
    fb_add = fb_sub.add_parser("add", help="route messages like MESSAGE to INTENT")
    fb_add.add_argument("message")
    fb_add.add_argument("intent", choices=["coding", "math", "default"])
    fb_sub.add_parser("clear", help="delete all corrections")
    args = parser.parse_args(argv)

    if args.command == "init":
        from .setup import run as init_run

        raise SystemExit(init_run(pack=args.pack, yes=args.yes))
    if args.command == "serve":
        from .server import serve

        serve(host=args.host, port=args.port, api_key=args.api_key)
    elif args.command == "feedback":
        store = FeedbackStore()
        if args.action == "list":
            entries = store.load()
            print("\n".join(f"{intent:<8} {message}" for message, intent in entries) or "no corrections yet")
            print(f"({len(entries)} stored in {store.path})")
        elif args.action == "add":
            store.add(args.message, args.intent)
            print(f"noted: messages like that will go to {args.intent}")
        else:
            print(f"deleted {store.clear()} corrections")
    elif args.command == "models":
        from .catalog import report

        print(report())
    elif args.command == "bench":
        from .bench import main as bench_main

        bench_main(download=args.download, max_tokens=args.max_tokens, json_path=args.json)
    else:
        repl()


def repl() -> None:
    print("BoltRoute REPL (type /help for commands). Models download on first use.")
    pool = ModelPool(max_loaded=config.MAX_LOADED_EXPERTS)
    router = Router(pool, feedback=FeedbackStore())
    experts = default_experts(pool)
    mem = Memory()
    state = {"last": None}

    while True:
        try:
            text = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue
        if text.startswith("/"):
            if not handle_command(text, mem, pool, router, state):
                break
            continue
        route = router.route(text)
        intent = route.intent
        state["last"] = text
        expert, fallback = ready_expert(experts.get(intent, experts["default"]), experts, router.model_name)
        if fallback:
            print(f"({fallback['reason']}: answering with {expert.model_name.split('@')[0]} instead. {fallback['detail']})")
        note = {"feedback": " (from your corrections)", "low-confidence": " (unsure, using the general model)"}.get(route.decided_by, "")
        print(f"[{intent}{note}] {expert.generate(text, mem)}")


def handle_command(text: str, mem: Memory, pool: ModelPool, router=None, state=None) -> bool:
    """Run a slash command. Returns False when the REPL should exit."""
    parts = text.split(maxsplit=2)
    cmd = parts[0]
    if cmd == "/help":
        print(HELP)
    elif cmd == "/add" and len(parts) == 3:
        mem.add_fact(parts[1], parts[2])
        print("added")
    elif cmd == "/edit" and len(parts) == 3:
        try:
            mem.edit_fact(parts[1], parts[2])
            print("edited")
        except KeyError as e:
            print(e.args[0])
    elif cmd == "/del" and len(parts) == 2:
        mem.delete_fact(parts[1])
        print("deleted")
    elif cmd in ("/mem", "/memory"):
        print(mem.get_all())
    elif cmd == "/models":
        status = pool.status()
        for m in status["loaded"]:
            tag = " (router, always loaded)" if m["pinned"] else ""
            print(f"{m['model'].split('@')[0]}  ~{m['estimated_bytes'] / GIB:.1f} GB{tag}")
        print("Mac: " + pool.governor.snapshot().describe())
    elif cmd == "/wrong" and router is not None:
        if len(parts) != 2:
            print(f"usage: /wrong <intent>  (one of: {', '.join(router.intents)})")
        elif not (state or {}).get("last"):
            print("nothing to correct yet")
        else:
            try:
                router.learn(state["last"], parts[1])
                print(f"noted: messages like that will go to {parts[1]}")
            except ValueError as e:
                print(e)
    elif cmd == "/exit":
        return False
    else:
        print("unknown command (try /help)")
    return True


if __name__ == "__main__":
    main()
