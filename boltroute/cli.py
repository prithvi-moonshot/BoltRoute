# Copyright 2026 Prithvi Rana
# SPDX-License-Identifier: Apache-2.0
"""Interactive REPL for BoltRoute."""
from . import config
from .experts import default_experts
from .memory import Memory
from .models import ModelPool
from .router import Router

HELP = """Commands:
  /add key value    save a fact about yourself
  /edit key value   change a saved fact
  /del key          delete a saved fact
  /mem              show saved facts
  /models           show which models are in memory
  /exit             quit"""


def main() -> None:
    print("BoltRoute REPL (type /help for commands). Models download on first use.")
    pool = ModelPool(max_loaded=config.MAX_LOADED_EXPERTS)
    router = Router(pool)
    experts = default_experts(pool)
    mem = Memory()

    while True:
        try:
            text = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue
        if text.startswith("/"):
            if not handle_command(text, mem, pool):
                break
            continue
        intent = router.classify(text)
        expert = experts.get(intent, experts["default"])
        print(f"[{intent}] {expert.generate(text, mem)}")


def handle_command(text: str, mem: Memory, pool: ModelPool) -> bool:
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
        print("\n".join(pool.loaded()) or "none")
    elif cmd == "/exit":
        return False
    else:
        print("unknown command (try /help)")
    return True


if __name__ == "__main__":
    main()
