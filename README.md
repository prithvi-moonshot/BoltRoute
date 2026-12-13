# ⚡ BoltRoute

**`model: "auto"` for your Mac.** One local, OpenAI-compatible endpoint that sends each request to the right small model, and won't load a model your Mac doesn't have the memory for.

[![PyPI](https://img.shields.io/pypi/v/boltroute)](https://pypi.org/project/boltroute/)
[![Python](https://img.shields.io/pypi/pyversions/boltroute)](https://pypi.org/project/boltroute/)
[![CI](https://github.com/prithvi-moonshot/BoltRoute/actions/workflows/ci.yml/badge.svg)](https://github.com/prithvi-moonshot/BoltRoute/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

```bash
pip install boltroute
boltroute init      # picks models that fit your Mac, asks before downloading
boltroute serve     # point any OpenAI-compatible app at http://127.0.0.1:8484/v1, model "auto"
```

![BoltRoute routing a coding, a math and a general question to different experts, learning from a correction, and reporting the Mac's memory](docs/demo.gif)

<sub>Recorded live on an M4 Mac with 16 GB under memory pressure, with no edits. The script is in [`docs/demo.tape`](docs/demo.tape).</sub>

## Why BoltRoute

- **It picks the model for you.** Each message goes to a coding, math or general expert in about 6 ms. When it picks wrong, `/wrong default` teaches it.
- **It doesn't push your Mac into swap.** Before every load it reads macOS memory pressure, free memory and swap. If a model won't fit, one that's already loaded answers, and the response says why.
- **It uses the models you already have.** Name experts `ollama:<model>` or `lmstudio:<model>`, or mix them with MLX models BoltRoute runs itself.
- **It's local and locked down.** The server listens on localhost only and there's no telemetry. It never runs code shipped in model repos, models are pinned to tested commits, and each PyPI release carries signed provenance from this repo.

## How it compares

BoltRoute isn't a replacement for Ollama or LM Studio. It can sit in front of them.

| | Picks the model per message | Checks macOS memory pressure before loading | Learns from your corrections |
|---|---|---|---|
| **BoltRoute** | Yes (`model: "auto"`) | Yes, and falls back to a loaded model | Yes |
| Ollama | No, the request names the model | Checks the model fits, unloads idle models (5 min default, up to 3 loaded) | No |
| LM Studio | No, the request names the model | Loads on first request, unloads after idle time or when the next one loads | No |
| llama-swap | No, routes by model name | Swaps to the requested model, unloads on idle timer | No |

Based on each project's documentation as of December 2026.

> **Status: early release (v0.1).** The terminal chat, the OpenAI-compatible API server (`boltroute serve`, with `model: "auto"`), the memory governor, `boltroute bench`, and Ollama and LM Studio backends work today. See the [roadmap](#roadmap) for what's next.

---

## How it works

1. **Router.** The router doesn't generate text. It turns each message into an embedding using `Qwen2.5-0.5B-Instruct` (the average of the model's final hidden states) and picks the intent (`coding`, `math` or `default`) whose [labeled examples](boltroute/examples.py) are closest. Messages unlike every example (such as "lol") go to the general model, and your corrections take priority (see [Teach the router](#teach-the-router)). This takes about 10 ms per message on an M4. The router model stays in memory.
2. **Experts.** The chosen expert is loaded on first use. By default only one expert stays in memory at a time; switching to another expert unloads the previous one (least recently used first).
3. **Memory governor.** Before loading a model, BoltRoute checks your Mac's real memory and won't load one that would leave too little free, which is when macOS starts swapping. If a model won't fit, an already-loaded model answers instead. See [Memory governor](#memory-governor).
4. **Saved facts.** Facts you save with `/add` are included in the expert's prompt for the rest of the session. They are not saved to disk.

| Role | Default model | License |
|---|---|---|
| Router | `mlx-community/Qwen2.5-0.5B-Instruct-4bit` | Apache-2.0 |
| General | `mlx-community/Qwen2.5-1.5B-Instruct-4bit` | Apache-2.0 |
| Coding | `mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit` | Apache-2.0 |
| Math | `mlx-community/Qwen2.5-Math-1.5B-Instruct-4bit` | Apache-2.0 |

Each default is pinned to an exact commit (see [`boltroute/config.py`](boltroute/config.py)), so you get the same files BoltRoute was tested with.

---

## Requirements

- A Mac with Apple Silicon (M1 or later)
- Python 3.11+

## Install

```bash
pip install boltroute      # or run it without installing: uvx boltroute
boltroute init             # picks models that fit your Mac and asks before downloading
```

`boltroute init` recommends a model set from your Mac's memory: **standard** (1.5B experts, about 2.9 GB to download) or, for Macs with 24 GB or more, **large** (7B experts, about 13 GB). It shows every model, its size and license, downloads only after you say yes, and saves your choice to `~/.boltroute/config.json`. Change sets any time with `boltroute init --pack standard` or `--pack large`. The large set hasn't been tested by the author yet.

### From source

```bash
git clone https://github.com/prithvi-moonshot/BoltRoute.git
cd BoltRoute
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Or run `make install`.

## Usage: terminal chat

```bash
boltroute          # or: boltroute chat
```

If you skipped `boltroute init`, each model downloads automatically the first time it's used, so the first answer for each role takes longer.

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
| `/wrong intent` | The last message should have gone to `intent`; BoltRoute remembers |
| `/exit` | Quit (or press Ctrl-D) |

## API server

`boltroute serve` runs an OpenAI-compatible API on your Mac, so any app that talks to OpenAI can use your local models instead.

```bash
boltroute serve            # http://127.0.0.1:8484/v1
```

Use `model: "auto"` and BoltRoute picks the expert for each request. Use `coding`, `math` or `default` to choose one yourself.

```bash
curl http://127.0.0.1:8484/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "auto", "messages": [{"role": "user", "content": "Write a Python function that checks if a number is prime."}]}'
```

With the official OpenAI Python SDK:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8484/v1", api_key="unused")
reply = client.chat.completions.create(
    model="auto",
    messages=[{"role": "user", "content": "Write a bash command to list files by size."}],
)
print(reply.choices[0].message.content)
```

In other apps, set the base URL to `http://127.0.0.1:8484/v1` and the model to `auto`. Without `--api-key`, any API key value is accepted.

**Endpoints:** `POST /v1/chat/completions` (streaming supported), `GET /v1/models`, `GET /health`, `GET /status` (loaded models and your Mac's memory), and `POST /v1/boltroute/feedback` (see [Teach the router](#teach-the-router)).

**Supported request fields:** `messages` (text only), `model`, `stream`, `stream_options.include_usage`, `max_tokens` / `max_completion_tokens`, `temperature` (default 0), `top_p`, `stop`.

**Which expert answered:** every response has `X-BoltRoute-Intent` and `X-BoltRoute-Model` headers, and a `boltroute` field with the intent, the router's scores, and `decided_by`: `examples`, `low-confidence`, `feedback`, or `requested` when you named an expert. The router reads the last user message. If the chosen expert couldn't answer (memory too tight, or Ollama or LM Studio unavailable), the response also has an `X-BoltRoute-Fallback` header with the reason and the details in `boltroute.fallback`.

**Speed (M4, 16 GB):** the first words of a streamed answer arrive in about 0.1 s once the expert is loaded. The first request to an expert also loads it, which takes about 1–2 s for a 1.5B model.

Requests are answered one at a time (MLX can't safely run two generations at once); others wait their turn.

| Option | Default | |
|---|---|---|
| `--host` / `BOLTROUTE_HOST` | `127.0.0.1` | Address to listen on |
| `--port` / `BOLTROUTE_PORT` | `8484` | Port |
| `--api-key` / `BOLTROUTE_API_KEY` | none | Require `Authorization: Bearer <key>` |

### Server security defaults

- **This Mac only.** It listens on `127.0.0.1`. To listen on your network (`--host 0.0.0.0`) you must set an API key; BoltRoute refuses to start without one.
- **Web pages can't use it.** Requests must address `localhost` (blocks DNS-rebinding attacks) and be sent as `application/json`, and the server grants no cross-origin (CORS) access. So a website you visit can't make your local models generate anything or read their answers.
- **Limits.** Request bodies are capped at 1 MB and answers at 8,192 tokens.
- **No conversation logging.** The server logs one line per request (method, path, status) and never the messages or answers.

## Use models from Ollama or LM Studio

Already have models in [Ollama](https://ollama.com) or [LM Studio](https://lmstudio.ai)? Point an expert at one instead of downloading again:

```bash
boltroute models    # lists what you have, with the exact name to use
BOLTROUTE_CODER_MODEL=ollama:qwen2.5-coder:1.5b \
BOLTROUTE_DEFAULT_MODEL=lmstudio:qwen2.5-7b-instruct \
boltroute serve
```

Name a model `ollama:<model>` or `lmstudio:<model key>`; anything else is an MLX model BoltRoute runs itself. You can mix all three. The router itself always runs on MLX (a 0.3 GB model, downloaded once).

- **Local only.** BoltRoute only talks to Ollama and LM Studio on this Mac (`localhost`), and refuses Ollama's cloud models (names like `gemma4:cloud`), which run on Ollama's servers.
- **Memory.** Before asking for a model the app hasn't loaded yet, BoltRoute runs the memory governor using the model's size on disk, and unloads its own MLX experts if that makes room. The app then loads and manages the model itself.
- **If the app isn't running, or the model isn't there,** an already-loaded model answers, and the response says why (`X-BoltRoute-Fallback: backend-unavailable`, `model-missing`, `not-local` or `low-memory`).
- **Settings:** `BOLTROUTE_OLLAMA_URL` (default `http://127.0.0.1:11434`), `BOLTROUTE_LMSTUDIO_URL` (default `http://127.0.0.1:1234`), and `BOLTROUTE_LMSTUDIO_API_KEY` if you turned on LM Studio's API token.
- `boltroute bench` times Ollama and LM Studio experts too: load (the first request), time to first token and speed. Memory is managed by the app, so it isn't measured.

## Memory governor

Running several local models on a 16 GB Mac usually ends the same way: one load too many, the Mac starts swapping, and everything freezes. BoltRoute checks before every load.

**What it reads** (no admin rights, no extra software):

- the kernel's memory pressure level (normal, warning or critical)
- how much memory the kernel considers free (the figure `memory_pressure` reports)
- swap in use
- MLX's own memory use, and the GPU's recommended working-set limit

**The rules for loading a model:**

| Memory pressure | Loads a new model only if |
|---|---|
| Normal | at least 2 GB stays free afterwards (`BOLTROUTE_MIN_FREE_GB`) |
| Warning | at least twice that stays free afterwards |
| Critical | never |

It also never goes past the GPU's working-set limit. A model's memory is estimated from its weight files, rounded up to leave room for answering.

**What happens when it doesn't fit:**

1. If unloading BoltRoute's own models would make enough room, it unloads them, least recently used first, until the new one fits.
2. If not, it loads nothing and unloads nothing. An already-loaded model answers: the general model if it's loaded, otherwise the most recently used one, otherwise the router's own model, which is always loaded.

The response says this happened (see [API server](#api-server)), and the terminal chat prints a note. `/models` in the terminal chat and `GET /status` on the server show what's loaded and the Mac's current memory:

```
> /models
mlx-community/Qwen2.5-0.5B-Instruct-4bit  ~0.5 GB (router, always loaded)
mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit  ~1.2 GB
Mac: 5.9 of 16 GB free, pressure warning, swap 6.4 GB, MLX 1.1 GB
```

## Configuration

Set these environment variables to change the defaults. A model value can be a local folder, a Hugging Face repo ID, or `repo@revision` to pin an exact commit.

| Variable | Default |
|---|---|
| `BOLTROUTE_ROUTER_MODEL` | `mlx-community/Qwen2.5-0.5B-Instruct-4bit` (pinned) |
| `BOLTROUTE_DEFAULT_MODEL` | `mlx-community/Qwen2.5-1.5B-Instruct-4bit` (pinned) |
| `BOLTROUTE_CODER_MODEL` | `mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit` (pinned) |
| `BOLTROUTE_MATH_MODEL` | `mlx-community/Qwen2.5-Math-1.5B-Instruct-4bit` (pinned) |
| `BOLTROUTE_MAX_LOADED_EXPERTS` | `1` |
| `BOLTROUTE_MIN_FREE_GB` | `2` (memory to keep free; doubled under warning pressure) |
| `BOLTROUTE_MIN_ROUTE_SCORE` | `0.4` (below this, a message goes to the general model) |
| `BOLTROUTE_FEEDBACK_FILE` | `~/.boltroute/feedback.jsonl` (your routing corrections) |
| `BOLTROUTE_MAX_TOKENS` | `512` |
| `BOLTROUTE_ALLOW_MODEL_CODE` | off (set to `1` to allow, see below) |

If you change a model, check its license before using it commercially; model weights carry their own terms.

## Security and privacy

- **No network after the first download.** A model already in your Hugging Face cache loads straight from disk; BoltRoute contacts Hugging Face only when a model is missing or its download is incomplete. A local folder path never touches the network. (We test this with all network connections blocked.)
- **No code from model repos.** `mlx-lm` will run a Python file a model repo names in its `config.json` (`model_file`). BoltRoute refuses such models by default, doesn't download Python files from model repos, and also tells `mlx-lm` to ignore `model_file`, so the file can't run even if the check is bypassed. Only for a model you trust, set `BOLTROUTE_ALLOW_MODEL_CODE=1`.
- **Pinned defaults.** Because the default models are pinned to commits, a change pushed to those repos can't reach you until a BoltRoute release updates the pin.
- **Model weights are data.** MLX models use `.safetensors`, a format that holds numbers only and can't run code.
- **Your corrections stay on this Mac.** A message is saved only when you correct the router, in a file only you can read (`~/.boltroute/feedback.jsonl`). `boltroute feedback clear` deletes it.

A model you choose without a `@revision` stays at whatever version you first downloaded. To update it, download it again (for example `hf download <repo>`), or pin a newer commit with `repo@revision`.

## Benchmark

`boltroute bench` measures BoltRoute on your own Mac in a few seconds:

```bash
boltroute bench                      # models you've downloaded
boltroute bench --json results.json  # also save full results to share
boltroute bench --download           # download missing models first
```

What it measures:

- **Routing:** accuracy on 50 labeled test messages (35 clear-cut, 15 deliberately ambiguous), kept separate from the router's own examples, plus time per routing decision.
- **Each downloaded expert:** load time, memory once loaded, time to first token, prompt and generation speed (tokens per second), and peak memory while answering.
- **The `auto` path:** from a message to the first token, including routing.
- **Context:** chip, RAM, macOS, MLX versions and memory pressure at the start, since all of these change the numbers.

Not measured yet: answer quality, and energy (reading power on macOS needs admin rights). The saved JSON contains no usernames or file paths.

Results on an M4 Mac with 16 GB (MLX 0.32.5, macOS 26.6.2, with the coding model's files already cached):

```
Routing: 47/50 correct (clear 35/35, ambiguous 12/15), median 6.3 ms, p95 10.8 ms; router ready in 0.63 s; 2 sent to the general model as low-confidence

Expert   Model                                Load   Memory  1st token  Gen tok/s    Peak
coding   Qwen2.5-Coder-1.5B-Instruct-4bit    0.29s   0.81GB       74ms      105.7  1.31GB

Auto (message to first token, model already loaded): coding 80 ms (routing 8 ms)
```

Bench uses only the built-in examples, never your corrections, so results stay comparable across Macs. The remaining misses: two tech-adjacent questions that aren't programming ("explain how neural networks learn") went to `coding`, and a follow-up ("ok now do the same thing but in TypeScript") went to `default`. The router only sees the last message, so it can't tell what "the same thing" refers to. The test messages were written by the BoltRoute author, so treat routing accuracy as a sanity check, not a standard benchmark.

To change routing for everyone, add examples to [`boltroute/examples.py`](boltroute/examples.py) or pass your own `(text, intent)` pairs to `Router(examples=...)`. New intents work the same way. To change it just for you, use corrections.

## Teach the router

When the router picks the wrong expert, tell it. BoltRoute saves the correction and routes that message, and close rewordings of it, your way from then on:

```
> explain how neural networks learn
[coding] ...
> /wrong default
noted: messages like that will go to default
> how do neural networks learn?
[default (from your corrections)] ...
```

Other ways to correct it:

```bash
boltroute feedback add "explain how neural networks learn" default
boltroute feedback list
boltroute feedback clear
curl http://127.0.0.1:8484/v1/boltroute/feedback -H "Content-Type: application/json" \
  -d '{"message": "explain how neural networks learn", "intent": "default"}'
```

**How it decides.** A correction applies to messages at least 0.96 similar to the one you corrected. Measured on the router model, close rewordings score 0.962–0.990, while related but different messages score lower. For example, after correcting "my laptop is slow", the coding question "how do I speed up my python code?" scores 0.937, so it still goes to `coding`.

**Low-confidence messages.** Messages that score under 0.4 against every intent (like "lol" or "double it") go to the general model, which can handle anything.

**How this was tested:**

- Rules were chosen on the 50 bench messages and checked on 30 fresh ones written before tuning.
- **Low-confidence rule.** A rule that also used the gap between the top two intents scored better on the 50, but worse on the 30 fresh messages (27 vs 29 of 30), so it was dropped.
- **Corrections.** With three corrections, the bench set went from 47 to 49/50 and the fresh set from 29 to 30/30. Related coding questions stayed with `coding`.

## Tests

```bash
pytest
```

The tests replace MLX with fakes, so they run in about a second and need no models.

## Roadmap

- **Conversation-aware routing**: use earlier messages for follow-ups like "now do the same in TypeScript".
- **Fuller benchmark**: answer quality and energy in `boltroute bench`, and a place to compare results across Macs.


## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
