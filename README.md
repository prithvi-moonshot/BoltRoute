# ⚡ BoltRoute

**A local-first LLM router for Apple Silicon, built on [MLX](https://github.com/ml-explore/mlx).**

BoltRoute sends each query to the small local model best suited to it. A tiny router model classifies the query, and a specialist model (coding, math, or general) answers it. Specialists load only when they're needed, so several of them can share a 16 GB Mac.

Everything runs on your machine. The only network traffic is downloading model weights from Hugging Face the first time each model is used.

> **Status: early prototype (v0.1).** The interactive REPL below works today. The OpenAI-compatible server with `model: "auto"` and the memory-pressure-aware model manager are on the [roadmap](#roadmap) and not built yet.

---

## How it works

1. **Router.** `Qwen2.5-0.5B-Instruct` classifies each message as `coding`, `math` or `default`. If its answer is unclear, keyword rules decide. The router stays in memory.
2. **Experts.** The chosen expert is loaded on first use. By default only one expert stays in memory at a time; switching to another expert unloads the previous one (least recently used first).
3. **Memory.** Facts you save with `/add` are included in the expert's prompt for the rest of the session. They are not saved to disk.

| Role | Default model | License |
|---|---|---|
| Router | `mlx-community/Qwen2.5-0.5B-Instruct-4bit` | Apache-2.0 |
| General | `mlx-community/Qwen2.5-1.5B-Instruct-4bit` | Apache-2.0 |
| Coding | `mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit` | Apache-2.0 |
| Math | `mlx-community/Qwen2.5-Math-1.5B-Instruct-4bit` | Apache-2.0 |

---

## Requirements

- A Mac with Apple Silicon (M1 or later)
- Python 3.11+

## Install

```bash
git clone https://github.com/prithvi-moonshot/BoltRoute.git
cd BoltRoute
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Or run `make install`.

## Usage

```bash
boltroute
```

Each model downloads automatically the first time it's used, so the first answer for each role takes longer.

```
> write a python function to reverse a list
[coding] def reverse_list(items):
    return items[::-1]
> /add favorite_color blue
added
> what is my favorite color?
[default] Your favorite color is blue.
```

Example output; actual answers depend on the models.

| Command | What it does |
|---|---|
| `/add key value` | Save a fact about yourself |
| `/edit key value` | Change a saved fact |
| `/del key` | Delete a saved fact |
| `/mem` | Show saved facts |
| `/models` | Show which models are in memory |
| `/exit` | Quit (or press Ctrl-D) |

## Configuration

Set these environment variables to change the defaults. Model values can be Hugging Face repo IDs or local paths.

| Variable | Default |
|---|---|
| `BOLTROUTE_ROUTER_MODEL` | `mlx-community/Qwen2.5-0.5B-Instruct-4bit` |
| `BOLTROUTE_DEFAULT_MODEL` | `mlx-community/Qwen2.5-1.5B-Instruct-4bit` |
| `BOLTROUTE_CODER_MODEL` | `mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit` |
| `BOLTROUTE_MATH_MODEL` | `mlx-community/Qwen2.5-Math-1.5B-Instruct-4bit` |
| `BOLTROUTE_MAX_LOADED_EXPERTS` | `1` |
| `BOLTROUTE_MAX_TOKENS` | `512` |

If you change a model, check its license before using it commercially; model weights carry their own terms.

## Tests

```bash
pytest
```

The tests replace MLX with fakes, so they run in about a second and need no models.

## Roadmap

- **`boltroute serve`**: an OpenAI-compatible local endpoint where `model: "auto"` picks the model per request.
- **Memory governor**: read macOS memory pressure and never load a model that would push the Mac into swap.
- **Use models you already have**: Ollama and LM Studio as backends.
- **Faster router**: an embedding classifier instead of a generating model.
- **`boltroute bench`**: measure quality, time to first token (including model load), memory and energy on your own Mac.

No benchmark numbers are published yet. They will come from `boltroute bench`, and you'll be able to reproduce them.

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
