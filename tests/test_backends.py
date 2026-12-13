# Copyright 2026 Prithvi Rana
# SPDX-License-Identifier: Apache-2.0
"""Ollama and LM Studio backends, tested against fake local servers that answer like the real apps."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import boltroute.backends as backends
from boltroute import config
from boltroute.backends import LMStudioBackend, OllamaBackend, require_local, split_spec
from boltroute.governor import GIB, ModelUnavailable
from boltroute.experts import Expert, ready_expert
from tests.conftest import budget_pool

OLLAMA_TAGS = {"models": [
    {"name": "qwen2.5-coder:1.5b", "model": "qwen2.5-coder:1.5b", "size": 986_000_000},
    {"name": "llama3.2:latest", "model": "llama3.2:latest", "size": 2_000_000_000},
    {"name": "gpt-oss:120b-cloud", "model": "gpt-oss:120b-cloud", "size": 384, "remote_host": "https://ollama.com:443"},
    {"name": "gemma4:cloud", "model": "gemma4:cloud", "size": 300},
]}
LMSTUDIO_MODELS = {"models": [
    {"type": "llm", "key": "qwen2.5-7b-instruct", "size_bytes": 4_700_000_000, "loaded_instances": [{"id": "x"}]},
    {"type": "llm", "key": "phi-4-mini", "size_bytes": 2_400_000_000, "loaded_instances": []},
    {"type": "embedding", "key": "nomic-embed", "size_bytes": 80_000_000, "loaded_instances": []},
]}


def make_fake(kind):
    state = {"requests": [], "loaded": set()}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send_json(self, payload):
            data = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if kind == "ollama" and self.path == "/api/tags":
                return self.send_json(OLLAMA_TAGS)
            if kind == "ollama" and self.path == "/api/ps":
                return self.send_json({"models": [{"name": n} for n in state["loaded"]]})
            if kind == "lmstudio" and self.path == "/api/v1/models":
                state["auth"] = self.headers.get("Authorization")
                return self.send_json(LMSTUDIO_MODELS)
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state["requests"].append(body)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for word in ["Hello", " from", f" {kind}"]:
                chunk = {"choices": [{"index": 0, "delta": {"content": word}, "finish_reason": None}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.write(f"data: {json.dumps({'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}]})}\n\n".encode())
            if kind == "ollama":  # Ollama documents include_usage; LM Studio doesn't
                usage = {"choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 3}}
                self.wfile.write(f"data: {json.dumps(usage)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_port}", state


@pytest.fixture
def apps(monkeypatch):
    ollama, ollama_url, ollama_state = make_fake("ollama")
    lms, lms_url, lms_state = make_fake("lmstudio")
    monkeypatch.setattr(config, "OLLAMA_URL", ollama_url)
    monkeypatch.setattr(config, "LMSTUDIO_URL", lms_url)
    monkeypatch.setattr(config, "LMSTUDIO_API_KEY", "lms-token")
    backends.reset_backends()
    yield {"ollama": ollama_state, "lmstudio": lms_state}
    backends.reset_backends()
    for httpd in (ollama, lms):
        httpd.shutdown()
        httpd.server_close()


def test_split_spec():
    assert split_spec("ollama:qwen2.5-coder:1.5b") == ("ollama", "qwen2.5-coder:1.5b")
    assert split_spec("lmstudio:phi-4-mini") == ("lmstudio", "phi-4-mini")
    assert split_spec("mlx-community/Qwen2.5-0.5B@abc") == (None, "mlx-community/Qwen2.5-0.5B@abc")


@pytest.mark.parametrize("url", ["http://192.168.1.20:11434", "http://example.com:1234", "https://ollama.com"])
def test_refuses_backends_off_this_mac(url):
    with pytest.raises(ValueError, match="only uses backends on localhost"):
        require_local(url)


@pytest.mark.parametrize("url", ["http://localhost:11434", "http://127.0.0.1:1234/", "http://[::1]:11434"])
def test_accepts_local_backends(url):
    assert require_local(url) == url.rstrip("/")


def test_ollama_models_and_cloud_detection(apps):
    apps["ollama"]["loaded"].add("llama3.2:latest")
    models = backends.get_backend("ollama").models()
    assert models["qwen2.5-coder:1.5b"].size == 986_000_000 and not models["qwen2.5-coder:1.5b"].loaded
    assert models["llama3.2:latest"].loaded
    assert not models["gpt-oss:120b-cloud"].local and not models["gemma4:cloud"].local


def test_ollama_find_rules(apps):
    b = backends.get_backend("ollama")
    assert b.find("llama3.2").name == "llama3.2:latest"  # bare name means :latest
    with pytest.raises(ModelUnavailable, match="ollama pull mistral") as e:
        b.find("mistral")
    assert e.value.kind == "model-missing"
    with pytest.raises(ModelUnavailable, match="cloud") as e:
        b.find("gemma4:cloud")
    assert e.value.kind == "not-local"


def test_ollama_streaming_uses_reported_usage(apps):
    pieces = list(backends.get_backend("ollama").stream_chat("qwen2.5-coder:1.5b", [{"role": "user", "content": "hi"}], 50, 0.0, 0.0))
    assert "".join(p.text for p in pieces) == "Hello from ollama"
    assert (pieces[-1].finish_reason, pieces[-1].prompt_tokens, pieces[-1].generation_tokens) == ("stop", 12, 3)
    sent = apps["ollama"]["requests"][0]
    assert sent["stream"] and sent["stream_options"] == {"include_usage": True} and sent["max_tokens"] == 50


def test_lmstudio_models_load_state_and_token(apps):
    models = backends.get_backend("lmstudio").models()
    assert set(models) == {"qwen2.5-7b-instruct", "phi-4-mini"}  # embedding models left out
    assert models["qwen2.5-7b-instruct"].loaded and not models["phi-4-mini"].loaded
    assert apps["lmstudio"]["auth"] == "Bearer lms-token"


def test_lmstudio_streaming_counts_pieces_without_usage(apps):
    pieces = list(backends.get_backend("lmstudio").stream_chat("phi-4-mini", [{"role": "user", "content": "hi"}], 50, 0.0, 0.0))
    assert "".join(p.text for p in pieces) == "Hello from lmstudio"
    assert pieces[-1].generation_tokens == 3


def test_unreachable_app_is_reported(monkeypatch):
    monkeypatch.setattr(config, "OLLAMA_URL", "http://127.0.0.1:9")  # nothing listens on port 9
    backends.reset_backends()
    with pytest.raises(ModelUnavailable, match="Can't reach Ollama") as e:
        backends.get_backend("ollama").models()
    assert e.value.kind == "backend-unavailable"
    backends.reset_backends()


# ---- experts using backends ----

def test_external_expert_answers(apps, fake_mlx):
    pool = budget_pool(100 * GIB, {})
    expert = Expert("coding", "ollama:qwen2.5-coder:1.5b", pool)
    expert.ensure_ready()
    assert "".join(p.text for p in expert.stream_chat([{"role": "user", "content": "hi"}])) == "Hello from ollama"
    assert apps["ollama"]["requests"][0]["messages"][0]["role"] == "system"  # default system prompt added


def test_not_loaded_external_model_goes_through_governor(apps, fake_mlx):
    pool = budget_pool(int(0.5 * GIB), {"router": 1})
    pool.get("router", pin=True)
    experts = {"coding": Expert("coding", "ollama:qwen2.5-coder:1.5b", pool), "default": Expert("default", "router", pool)}
    expert, fallback = ready_expert(experts["coding"], experts, "router")
    assert fallback["reason"] == "low-memory" and expert.model_name == "router"


def test_loaded_external_model_skips_memory_check(apps, fake_mlx):
    apps["ollama"]["loaded"].add("qwen2.5-coder:1.5b")
    pool = budget_pool(1, {})  # no room for anything new
    expert, fallback = ready_expert(Expert("coding", "ollama:qwen2.5-coder:1.5b", pool), {}, "router")
    assert fallback is None and expert.external


def test_fallback_when_app_is_down_or_model_is_cloud(apps, fake_mlx, monkeypatch):
    pool = budget_pool(100 * GIB, {"router": 1})
    pool.get("router", pin=True)
    _, fallback = ready_expert(Expert("coding", "ollama:gemma4:cloud", pool), {}, "router")
    assert fallback["reason"] == "not-local"
    monkeypatch.setattr(config, "OLLAMA_URL", "http://127.0.0.1:9")
    backends.reset_backends()
    expert, fallback = ready_expert(Expert("coding", "ollama:qwen2.5-coder:1.5b", pool), {}, "router")
    assert fallback["reason"] == "backend-unavailable" and expert.model_name == "router"


def test_catalog_lists_models_with_names_to_use(apps, fake_mlx, monkeypatch):
    import boltroute.catalog as catalog

    monkeypatch.setattr(catalog, "mlx_models", lambda: [])
    text = catalog.report()
    assert "ollama:qwen2.5-coder:1.5b" in text and "lmstudio:qwen2.5-7b-instruct" in text
    assert "ollama:gemma4:cloud" in text and "cloud model: not usable" in text
    assert "lmstudio:qwen2.5-7b-instruct  4.4 GB (loaded)" in text


def test_bench_times_external_expert(apps, fake_mlx):
    import boltroute.bench as bench

    pool = budget_pool(100 * GIB, {})
    r = bench.bench_model(pool, Expert("coding", "ollama:qwen2.5-coder:1.5b", pool), ["hi", "there"], 20)
    assert r["backend"] == "ollama" and r["memory_gb"] is None and len(r["runs"]) == 2
    assert r["generation_tps"] >= 0


def test_server_routes_to_ollama_end_to_end(apps, fake_mlx, monkeypatch):
    import urllib.request

    from boltroute.experts import default_experts
    from boltroute.models import ModelPool
    from boltroute.router import Router
    from boltroute.server import App, build_server
    from tests.conftest import SMALL_EXAMPLES

    monkeypatch.setattr(config, "CODER_MODEL", "ollama:qwen2.5-coder:1.5b")
    pool = ModelPool()
    httpd = build_server(App(Router(pool, examples=SMALL_EXAMPLES), default_experts(pool)), "127.0.0.1", 0, None)
    threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
    try:
        body = {"model": "auto", "messages": [{"role": "user", "content": "write a python function"}]}
        req = urllib.request.Request(f"http://127.0.0.1:{httpd.server_port}/v1/chat/completions",
                                     data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req) as r:
            data, headers = json.loads(r.read()), dict(r.headers)
        assert headers["X-BoltRoute-Model"] == "ollama:qwen2.5-coder:1.5b"
        assert data["choices"][0]["message"]["content"] == "Hello from ollama"
        assert data["usage"]["completion_tokens"] == 3
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_bench_auto_times_measured_external_expert(apps, fake_mlx, monkeypatch):
    import boltroute.bench as bench
    from boltroute.experts import default_experts
    from boltroute.models import ModelPool
    from boltroute.router import Router
    from tests.conftest import SMALL_EXAMPLES

    monkeypatch.setattr(config, "CODER_MODEL", "ollama:qwen2.5-coder:1.5b")
    pool = ModelPool()
    experts = default_experts(pool)
    router = Router(pool, examples=SMALL_EXAMPLES + [("write a python function that checks a palindrome", "coding")])
    measured = {"coding": {"load_s": 1.0}, "math": {"skipped": "x"}, "default": {"skipped": "x"}}
    runs = bench.bench_auto(router, experts, 8, measured)["runs"]
    assert [r["intent"] for r in runs] == ["coding"] and runs[0]["first_token_ms"] >= 0
