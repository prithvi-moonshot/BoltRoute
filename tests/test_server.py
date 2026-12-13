# Copyright 2026 Prithvi Rana
# SPDX-License-Identifier: Apache-2.0
"""HTTP-level tests of `boltroute serve`, using fake models."""
import json
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Optional

import pytest

from boltroute import config
from boltroute.experts import default_experts
from boltroute.models import ModelPool
from boltroute.router import Router
from boltroute.server import App, StopFilter, build_server, check_bind, host_header_name
from tests.conftest import SMALL_EXAMPLES, budget_pool


@dataclass
class Piece:
    text: str
    finish_reason: Optional[str]
    prompt_tokens: int
    generation_tokens: int


def fake_stream(model, tokenizer, prompt, max_tokens=256, sampler=None):
    words = f"{model.name.split('@')[0]} says hello STOP world".split()
    for i, w in enumerate(words[:max_tokens]):
        last = i == len(words) - 1 or i == max_tokens - 1
        finish = ("stop" if i == len(words) - 1 else "length") if last else None
        yield Piece(w + ("" if last else " "), finish, 7, i + 1)


@pytest.fixture
def server(fake_mlx, monkeypatch):
    import boltroute.experts as experts

    monkeypatch.setattr(experts, "stream_generate", fake_stream)
    monkeypatch.setattr(experts, "make_sampler", lambda **kw: None)
    started = []

    def start(api_key=None, pool=None):
        pool = pool or ModelPool()
        app = App(Router(pool, examples=SMALL_EXAMPLES), default_experts(pool))
        httpd = build_server(app, "127.0.0.1", 0, api_key)
        threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
        started.append(httpd)
        return f"http://127.0.0.1:{httpd.server_port}"

    yield start
    for httpd in started:
        httpd.shutdown()
        httpd.server_close()


def call(url, path, body=None, headers=None, method=None, raw=None):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    h = {"Content-Type": "application/json"} if data is not None else {}
    h.update(headers or {})
    req = urllib.request.Request(url + path, data=data, headers=h, method=method)
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, dict(r.headers), r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read().decode()


def chat(content="write a python function", **extra):
    return {"messages": [{"role": "user", "content": content}], **extra}


def test_health_and_models(server):
    url = server()
    status, _, body = call(url, "/health")
    assert status == 200 and json.loads(body)["status"] == "ok"
    ids = [m["id"] for m in json.loads(call(url, "/v1/models")[2])["data"]]
    assert ids == ["auto", "coding", "default", "math"]


def test_auto_routes_and_reports_choice(server):
    status, headers, body = call(server(), "/v1/chat/completions", chat(model="auto"))
    data = json.loads(body)
    assert status == 200
    assert headers["X-BoltRoute-Intent"] == "coding"
    assert data["model"] == config.CODER_MODEL
    assert data["choices"][0]["message"]["content"].startswith("mlx-community/Qwen2.5-Coder")
    assert data["choices"][0]["finish_reason"] == "stop"
    assert data["usage"] == {"prompt_tokens": 7, "completion_tokens": 5, "total_tokens": 12}
    assert set(data["boltroute"]["scores"]) == {"coding", "math", "default"}


def test_model_defaults_to_auto_and_named_expert_skips_routing(server):
    url = server()
    assert json.loads(call(url, "/v1/chat/completions", chat())[2])["boltroute"]["intent"] == "coding"
    data = json.loads(call(url, "/v1/chat/completions", chat(model="math"))[2])
    assert data["model"] == config.MATH_MODEL and data["boltroute"]["scores"] is None


def test_stop_sequence_cuts_answer(server):
    data = json.loads(call(server(), "/v1/chat/completions", chat(stop=["STOP"]))[2])
    assert data["choices"][0]["message"]["content"].endswith("says hello ")
    assert data["choices"][0]["finish_reason"] == "stop"


def test_max_tokens_limits_length(server):
    data = json.loads(call(server(), "/v1/chat/completions", chat(max_tokens=2))[2])
    assert data["choices"][0]["finish_reason"] == "length"
    assert data["usage"]["completion_tokens"] == 2


def test_streaming(server):
    status, headers, body = call(server(), "/v1/chat/completions", chat(stream=True, stream_options={"include_usage": True}))
    assert status == 200 and headers["Content-Type"] == "text/event-stream"
    assert headers["X-BoltRoute-Intent"] == "coding"
    events = [line[6:] for line in body.splitlines() if line.startswith("data: ")]
    assert events[-1] == "[DONE]"
    chunks = [json.loads(e) for e in events[:-1]]
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
    assert text.startswith("mlx-community/Qwen2.5-Coder") and text.endswith("world")
    assert any(c["choices"] and c["choices"][0]["finish_reason"] == "stop" for c in chunks)
    assert chunks[-1]["usage"]["completion_tokens"] == 5
    assert all(c["model"] == config.CODER_MODEL for c in chunks)


def test_streaming_with_stop_never_sends_the_stop_text(server):
    body = call(server(), "/v1/chat/completions", chat(stream=True, stop=["STOP"]))[2]
    text = "".join(
        json.loads(line[6:])["choices"][0]["delta"].get("content", "")
        for line in body.splitlines()
        if line.startswith("data: {")
    )
    assert "STOP" not in text and text.endswith("says hello ")


def test_text_parts_are_accepted_and_images_rejected(server):
    url = server()
    parts = [{"type": "text", "text": "write a python"}, {"type": "text", "text": "function"}]
    assert call(url, "/v1/chat/completions", chat(parts))[0] == 200
    status, _, body = call(url, "/v1/chat/completions", chat([{"type": "image_url", "image_url": {"url": "x"}}]))
    assert status == 400 and "text" in json.loads(body)["error"]["message"]


@pytest.mark.parametrize(
    "body,status",
    [
        ({"messages": []}, 400),
        ({"messages": [{"role": "robot", "content": "hi"}]}, 400),
        ({"messages": [{"role": "system", "content": "hi"}]}, 400),
        (chat(model="gpt-4"), 404),
        (chat(max_tokens=0), 400),
        (chat(temperature="hot"), 400),
        (chat(stop=[""]), 400),
    ],
)
def test_bad_requests(server, body, status):
    code, _, text = call(server(), "/v1/chat/completions", body)
    assert code == status and "error" in json.loads(text)


def test_body_rules(server):
    url = server()
    assert call(url, "/v1/chat/completions", raw=b"{not json")[0] == 400
    assert call(url, "/v1/chat/completions", raw=b"[]")[0] == 400
    assert call(url, "/v1/chat/completions", raw=b"{}", headers={"Content-Type": "text/plain"})[0] == 415
    assert call(url, "/v1/chat/completions", raw=b"x" * 1_000_001)[0] == 413
    assert call(url, "/nope", chat())[0] == 404


def test_rejects_non_local_host_header(server):
    url = server()
    status, _, body = call(url, "/v1/models", headers={"Host": "evil.example:8484"})
    assert status == 403
    assert call(url, "/v1/models", headers={"Host": "localhost:8484"})[0] == 200


def test_api_key(server):
    url = server(api_key="s3cret")
    assert call(url, "/v1/models")[0] == 401
    assert call(url, "/v1/models", headers={"Authorization": "Bearer wrong"})[0] == 401
    assert call(url, "/v1/models", headers={"Authorization": "Bearer s3cret"})[0] == 200


def test_refuses_network_listen_without_key():
    with pytest.raises(SystemExit, match="API key"):
        check_bind("0.0.0.0", None)
    check_bind("0.0.0.0", "key")
    check_bind("127.0.0.1", None)
    check_bind("::1", None)


def test_host_header_parsing():
    assert host_header_name("localhost:8484") == "localhost"
    assert host_header_name("[::1]:8484") == "::1"
    assert host_header_name("127.0.0.1") == "127.0.0.1"
    assert host_header_name("Evil.Example:1") == "evil.example"


def test_stop_filter_holds_back_partial_matches():
    f = StopFilter(["</end>"])
    out = f.feed("hello </e") + f.feed("nd> ignored")
    assert out == "hello " and f.stopped and f.flush() == ""
    g = StopFilter(["XYZ"])
    assert g.feed("abc") + g.feed("XY") + g.feed("q") + g.flush() == "abcXYq"


def test_low_memory_falls_back_to_loaded_model(server):
    sizes = {config.ROUTER_MODEL: 1, config.CODER_MODEL: 50, config.DEFAULT_MODEL: 2}
    url = server(pool=budget_pool(10, sizes))
    status, headers, body = call(url, "/v1/chat/completions", chat("write a python function"))
    data = json.loads(body)
    assert status == 200
    assert headers["X-BoltRoute-Intent"] == "coding"
    assert headers["X-BoltRoute-Fallback"] == "low-memory"
    assert data["model"] == config.ROUTER_MODEL  # nothing else loaded, so the router's model answers
    assert data["boltroute"]["fallback"]["reason"] == "low-memory"
    assert "Not loading" in data["boltroute"]["fallback"]["detail"]


def test_streaming_fallback_header(server):
    sizes = {config.ROUTER_MODEL: 1, config.CODER_MODEL: 50}
    status, headers, _ = call(server(pool=budget_pool(10, sizes)), "/v1/chat/completions", chat(stream=True))
    assert status == 200 and headers["X-BoltRoute-Fallback"] == "low-memory"


def test_no_fallback_header_when_model_fits(server):
    _, headers, body = call(server(), "/v1/chat/completions", chat())
    assert "X-BoltRoute-Fallback" not in headers and "fallback" not in json.loads(body)["boltroute"]


def test_status_endpoint(server):
    url = server()
    call(url, "/v1/chat/completions", chat())
    status, _, body = call(url, "/status")
    data = json.loads(body)
    assert status == 200
    assert [m["model"] for m in data["loaded"]] == [config.ROUTER_MODEL, config.CODER_MODEL]
    assert {"total", "available", "pressure", "swap_used"} <= set(data["memory"])
