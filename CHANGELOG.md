# Changelog

## 0.1.0 (unreleased)

First release. BoltRoute runs on Apple Silicon Macs with Python 3.11 or later.

### Added

- **Routing.** A small router model (Qwen2.5-0.5B) sends each message to a coding, math or general expert by comparing it with labeled examples (about 6 ms per message). Messages unlike every example go to the general model. 47 of 50 test messages route correctly.
- **Corrections.** `/wrong <intent>`, `boltroute feedback` and `POST /v1/boltroute/feedback` teach the router, and the correction applies to that message and close rewordings. Corrections stay on your Mac.
- **`boltroute serve`.** An OpenAI-compatible API (`/v1/chat/completions` with streaming, `/v1/models`) where `model: "auto"` routes each request. Tested with the official OpenAI Python SDK.
- **Memory governor.** Reads macOS memory pressure, free memory and swap before every load. It won't load a model that would leave too little free, and an already-loaded model answers instead.
- **Ollama and LM Studio backends.** Experts can be `ollama:<model>` or `lmstudio:<model>`, mixed with MLX models. Tested live against Ollama 0.40.21.
- **`boltroute init`.** Recommends and downloads a model set that fits your Mac, after asking.
- **`boltroute bench`.** Measures routing accuracy, load time, memory, time to first token and speed on your Mac, and can save shareable JSON.
- **`boltroute models`.** Lists usable models from MLX, Ollama and LM Studio.

### Security and privacy

- Local only. The server listens on 127.0.0.1 and needs an API key for any other address. Requests must address localhost and be JSON, and no cross-origin access is granted.
- After the first download, models load from disk with no network access. Code shipped in model repos is never downloaded or run. Default models are pinned to tested commits.
- Ollama cloud models are refused, and backends must be on this Mac.
- Conversations are never logged. Routing corrections are saved only when you make one, in a file only you can read.

### Known limitations

- Routing reads only the last message, so follow-ups like "now do the same in TypeScript" can go to the wrong expert.
- The large model set and LM Studio haven't been tested on real hardware or the real app yet.
- `boltroute bench` doesn't measure answer quality or energy.
