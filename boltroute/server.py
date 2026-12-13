# Copyright 2026 Prithvi Rana
# SPDX-License-Identifier: Apache-2.0
"""OpenAI-compatible HTTP server.

`model: "auto"` routes each request to the best expert; `model: "coding"` (or
any other intent name) skips routing. Built on the standard library only.

Security defaults:
- Listens on 127.0.0.1. Listening on any other address requires an API key.
- When listening on localhost, requests must name localhost in the Host header
  (blocks DNS-rebinding attacks from web pages).
- POST bodies must be JSON (`Content-Type: application/json`) and at most 1 MB.
- Request and response text is never logged.
"""
import hmac
import json
import socket
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, Iterator, List, Optional, Tuple

from . import __version__, config
from .experts import Expert, default_experts, ready_expert
from .feedback import FeedbackStore
from .models import ModelPool
from .net import is_loopback
from .router import Router

MAX_BODY_BYTES = 1_000_000
MAX_TOKENS_LIMIT = 8192
LOCAL_HOSTNAMES = {"localhost", "127.0.0.1", "::1"}
ROLES = {"system", "user", "assistant"}


class APIError(Exception):
    def __init__(self, status: int, message: str, code: str = "invalid_request_error"):
        super().__init__(message)
        self.status, self.message, self.code = status, message, code


def host_header_name(value: str) -> str:
    """'localhost:8484' -> 'localhost'; '[::1]:8484' -> '::1'."""
    value = value.strip().lower()
    if value.startswith("["):
        return value[1 : value.find("]")] if "]" in value else value
    return value.rsplit(":", 1)[0] if value.count(":") == 1 else value


def message_text(content) -> str:
    """OpenAI content is a string or a list of parts; only text parts are supported."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts = []
        for part in content:
            if not isinstance(part, dict) or part.get("type") != "text":
                raise APIError(400, "Only text content is supported (no images or audio).")
            texts.append(str(part.get("text", "")))
        return "\n".join(texts)
    if content is None:
        return ""
    raise APIError(400, "Message content must be a string or a list of text parts.")


def parse_messages(raw) -> List[Dict[str, str]]:
    if not isinstance(raw, list) or not raw:
        raise APIError(400, "'messages' must be a non-empty list.")
    messages = []
    for m in raw:
        if not isinstance(m, dict) or m.get("role") not in ROLES:
            raise APIError(400, "Each message needs a role of system, user or assistant.")
        messages.append({"role": m["role"], "content": message_text(m.get("content"))})
    if not any(m["role"] == "user" for m in messages):
        raise APIError(400, "At least one message must have role 'user'.")
    return messages


def parse_stop(raw) -> List[str]:
    if raw is None:
        return []
    stops = [raw] if isinstance(raw, str) else raw
    if not isinstance(stops, list) or not all(isinstance(s, str) and s for s in stops) or len(stops) > 4:
        raise APIError(400, "'stop' must be a string or a list of up to 4 non-empty strings.")
    return stops


def number(body: dict, key: str, default, low, high, kind=float):
    value = body.get(key, default)
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise APIError(400, f"'{key}' must be a number.")
    if not low <= value <= high:
        raise APIError(400, f"'{key}' must be between {low} and {high}.")
    return kind(value)


class StopFilter:
    """Cuts streamed text at the first stop sequence, holding back text that might
    be the start of one so it is never sent early."""

    def __init__(self, stops: List[str]):
        self.stops = stops
        self.hold = max((len(s) for s in stops), default=1) - 1
        self.buffer = ""
        self.stopped = False

    def feed(self, text: str) -> str:
        if self.stopped:
            return ""
        self.buffer += text
        for s in self.stops:
            i = self.buffer.find(s)
            if i != -1:
                out, self.buffer, self.stopped = self.buffer[:i], "", True
                return out
        if len(self.buffer) <= self.hold:
            return ""
        cut = len(self.buffer) - self.hold
        out, self.buffer = self.buffer[:cut], self.buffer[cut:]
        return out

    def flush(self) -> str:
        out, self.buffer = ("" if self.stopped else self.buffer), ""
        return out


class App:
    """Request handling, independent of the HTTP plumbing."""

    def __init__(self, router: Router, experts: Dict[str, Expert]):
        self.router = router
        self.experts = experts
        # MLX generation is not safe to run concurrently; serve one at a time.
        self.lock = threading.Lock()

    def models(self) -> dict:
        now = int(time.time())
        ids = ["auto"] + sorted(self.experts)
        return {
            "object": "list",
            "data": [{"id": i, "object": "model", "created": now, "owned_by": "boltroute"} for i in ids],
        }

    def pick_expert(self, model: str, messages) -> Tuple[Expert, Optional[dict]]:
        """Returns (expert, routing) where routing is {"scores", "decided_by"} for "auto", else None."""
        if model == "auto":
            last_user = next(m["content"] for m in reversed(messages) if m["role"] == "user")
            route = self.router.route(last_user)
            routing = {"scores": route.scores, "decided_by": route.decided_by}
            return self.experts.get(route.intent, self.experts["default"]), routing
        if model in self.experts:
            return self.experts[model], None
        choices = ", ".join(["auto"] + sorted(self.experts))
        raise APIError(404, f"Unknown model '{model}'. Use one of: {choices}.", "model_not_found")

    def prepare(self, body: dict):
        messages = parse_messages(body.get("messages"))
        model = body.get("model") or "auto"
        if not isinstance(model, str):
            raise APIError(400, "'model' must be a string.")
        tokens_key = "max_completion_tokens" if body.get("max_completion_tokens") is not None else "max_tokens"
        params = {
            "max_tokens": number(body, tokens_key, config.MAX_TOKENS, 1, MAX_TOKENS_LIMIT, int),
            "temperature": number(body, "temperature", 0.0, 0.0, 2.0),
            "top_p": number(body, "top_p", 0.0, 0.0, 1.0),
        }
        stops = parse_stop(body.get("stop"))
        return messages, model, params, stops

    def choose(self, model: str, messages):
        """Pick the expert and get its model into memory, before any response is sent.

        Returns (expert, scores, fallback): if the chosen model doesn't fit in memory,
        `expert` answers with an already-loaded model and `fallback` says why.
        """
        expert, scores = self.pick_expert(model, messages)
        expert, fallback = ready_expert(expert, self.experts, self.router.model_name)
        return expert, scores, fallback

    def status(self) -> dict:
        return self.router.pool.status()

    def feedback(self, body: dict) -> dict:
        message, intent = body.get("message"), body.get("intent")
        if not isinstance(message, str) or not message.strip():
            raise APIError(400, "'message' must be a non-empty string.")
        if intent not in self.router.intents:
            raise APIError(400, f"'intent' must be one of: {', '.join(self.router.intents)}.")
        self.router.learn(message, intent)
        return {"stored": True, "intent": intent}

    def run(self, expert: Expert, scores, messages, params, stops, fallback=None) -> Iterator[Tuple[str, Optional[dict]]]:
        """Yields (text, None) pieces, then ("", info) once with the result details.
        Must be consumed while holding self.lock."""
        info = {"intent": expert.name, "model": expert.model_name, "scores": scores, "fallback": fallback}
        stop = StopFilter(stops)
        finish, prompt_tokens, completion_tokens = "length", 0, 0
        for r in expert.stream_chat(messages, **params):
            piece = stop.feed(r.text)
            if piece:
                yield piece, None
            prompt_tokens, completion_tokens = r.prompt_tokens, r.generation_tokens
            if stop.stopped:
                finish = "stop"
                break
            if r.finish_reason:
                finish = r.finish_reason
        tail = stop.flush()
        if tail:
            yield tail, None
        info.update(
            finish_reason=finish,
            usage={
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        )
        yield "", info


def make_handler(app: App, api_key: Optional[str], check_host: bool):
    class Handler(BaseHTTPRequestHandler):
        server_version = f"BoltRoute/{__version__}"
        protocol_version = "HTTP/1.0"

        # ---- plumbing ----
        def log_message(self, fmt, *args):  # never log bodies; one short line per request
            sys.stderr.write(f"{self.address_string()} {fmt % args}\n")

        def send_json(self, status: int, payload: dict, headers: Optional[dict] = None):
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def send_error_json(self, err: APIError):
            self.send_json(err.status, {"error": {"message": err.message, "type": err.code, "code": err.code}})

        def guard(self):
            if check_host and host_header_name(self.headers.get("Host", "")) not in LOCAL_HOSTNAMES:
                raise APIError(403, "Requests must be addressed to localhost.", "forbidden")
            if api_key:
                given = self.headers.get("Authorization", "")
                if not hmac.compare_digest(given.encode(), f"Bearer {api_key}".encode()):
                    raise APIError(401, "Missing or wrong API key.", "invalid_api_key")

        def read_json(self) -> dict:
            if self.headers.get("Content-Type", "").split(";")[0].strip().lower() != "application/json":
                raise APIError(415, "Content-Type must be application/json.")
            try:
                length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                raise APIError(411, "Content-Length is required.")
            if length < 0 or length > MAX_BODY_BYTES:
                # Drain moderately large bodies so the client sees the 413 instead
                # of a connection reset; anything bigger is cut off unread.
                if 0 < length <= 10 * MAX_BODY_BYTES:
                    remaining = length
                    while remaining > 0:
                        got = self.rfile.read(min(remaining, 65536))
                        if not got:
                            break
                        remaining -= len(got)
                raise APIError(413, "Request body is too large (limit 1 MB).")
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
            except (json.JSONDecodeError, UnicodeDecodeError):
                raise APIError(400, "Request body is not valid JSON.")
            if not isinstance(body, dict):
                raise APIError(400, "Request body must be a JSON object.")
            return body

        # ---- routes ----
        def do_GET(self):
            try:
                self.guard()
                path = self.path.split("?")[0].rstrip("/")
                if path == "/health":
                    self.send_json(200, {"status": "ok", "version": __version__})
                elif path == "/status":
                    self.send_json(200, app.status())
                elif path == "/v1/models":
                    self.send_json(200, app.models())
                else:
                    raise APIError(404, "Not found.", "not_found")
            except APIError as e:
                self.send_error_json(e)

        def do_POST(self):
            try:
                self.guard()
                path = self.path.split("?")[0].rstrip("/")
                if path == "/v1/boltroute/feedback":
                    body = self.read_json()
                    with app.lock:
                        return self.send_json(200, app.feedback(body))
                if path != "/v1/chat/completions":
                    raise APIError(404, "Not found.", "not_found")
                body = self.read_json()
                prepared = app.prepare(body)
                stream = bool(body.get("stream"))
                include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
            except APIError as e:
                return self.send_error_json(e)

            messages, model, params, stops = prepared
            with app.lock:
                started = False
                try:
                    expert, scores, fallback = app.choose(model, messages)
                    pieces = app.run(expert, scores, messages, params, stops, fallback)
                    started = True
                    if stream:
                        self.stream_response(expert, fallback, pieces, include_usage)
                    else:
                        self.full_response(pieces)
                except APIError as e:
                    self.send_error_json(e)
                except (BrokenPipeError, ConnectionResetError):
                    pass  # client went away; stop generating
                except Exception as e:  # never leak internals or request text
                    sys.stderr.write(f"error during generation: {type(e).__name__}\n")
                    if not started or not stream:
                        self.send_error_json(APIError(500, f"Generation failed ({type(e).__name__}).", "server_error"))

        def full_response(self, pieces):
            text, info = [], None
            for piece, done in pieces:
                if done:
                    info = done
                else:
                    text.append(piece)
            self.send_json(
                200,
                {
                    "id": f"chatcmpl-{uuid.uuid4().hex}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": info["model"],
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "".join(text)},
                            "finish_reason": info["finish_reason"],
                        }
                    ],
                    "usage": info["usage"],
                    "boltroute": boltroute_field(info),
                },
                route_headers(info),
            )

        def stream_response(self, expert: Expert, fallback, pieces, include_usage: bool):
            cid, created, model = f"chatcmpl-{uuid.uuid4().hex}", int(time.time()), expert.model_name
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            for k, v in route_headers({"intent": expert.name, "model": model, "fallback": fallback}).items():
                self.send_header(k, v)
            self.end_headers()

            def event(choices, **extra):
                payload = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model, "choices": choices}
                payload.update(extra)
                self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode())
                self.wfile.flush()

            def delta(d, finish=None):
                return [{"index": 0, "delta": d, "finish_reason": finish}]

            event(delta({"role": "assistant", "content": ""}))
            for piece, info in pieces:
                if info is None:
                    event(delta({"content": piece}))
                    continue
                event(delta({}, info["finish_reason"]), boltroute=boltroute_field(info))
                if include_usage:
                    event([], usage=info["usage"])
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    return Handler


def route_headers(info: dict) -> dict:
    headers = {"X-BoltRoute-Intent": info["intent"], "X-BoltRoute-Model": info["model"]}
    if info.get("fallback"):
        headers["X-BoltRoute-Fallback"] = info["fallback"]["reason"]
    return headers


def boltroute_field(info: dict) -> dict:
    routing = info["scores"]  # {"scores", "decided_by"} when routed by "auto", else None
    field = {
        "intent": info["intent"],
        "scores": routing["scores"] if routing else None,
        "decided_by": routing["decided_by"] if routing else "requested",
    }
    if info.get("fallback"):
        field["fallback"] = info["fallback"]
    return field


def check_bind(host: str, api_key: Optional[str]) -> None:
    if not is_loopback(host) and not api_key:
        raise SystemExit(
            f"Refusing to listen on {host} without an API key: anyone on your network could use it. "
            "Pass --api-key (or set BOLTROUTE_API_KEY), or keep the default host 127.0.0.1."
        )


def build_server(app: App, host: str, port: int, api_key: Optional[str]) -> ThreadingHTTPServer:
    check_bind(host, api_key)

    class Server(ThreadingHTTPServer):
        daemon_threads = True
        address_family = socket.AF_INET6 if ":" in host else socket.AF_INET

    return Server((host, port), make_handler(app, api_key, check_host=is_loopback(host)))


def serve(host: str = "127.0.0.1", port: int = 8484, api_key: Optional[str] = None) -> None:
    check_bind(host, api_key)
    print("Loading router...", flush=True)
    pool = ModelPool(max_loaded=config.MAX_LOADED_EXPERTS)
    app = App(Router(pool, feedback=FeedbackStore()), default_experts(pool))
    httpd = build_server(app, host, port, api_key)
    shown = f"[{host}]" if ":" in host else host
    print(f"BoltRoute {__version__} serving an OpenAI-compatible API at http://{shown}:{httpd.server_port}/v1")
    print('Use model "auto" to route each request, or one of: ' + ", ".join(sorted(app.experts)))
    print("Press Ctrl-C to stop.", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
