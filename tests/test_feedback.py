# Copyright 2026 Prithvi Rana
# SPDX-License-Identifier: Apache-2.0
"""Low-confidence routing and learning from corrections."""
import json
import stat

import pytest

from boltroute import config
from boltroute.cli import handle_command, main
from boltroute.feedback import FeedbackStore
from boltroute.memory import Memory
from boltroute.models import ModelPool
from boltroute.router import Router
from tests.conftest import SMALL_EXAMPLES


@pytest.fixture
def store(tmp_path):
    return FeedbackStore(str(tmp_path / "bolt" / "feedback.jsonl"))


def router(store=None, **kw):
    return Router(ModelPool(), model_name="r", examples=SMALL_EXAMPLES, feedback=store, **kw)


def test_routes_by_examples(fake_mlx):
    route = router().route("fix the python bug")
    assert (route.intent, route.decided_by) == ("coding", "examples")
    assert set(route.scores) == {"coding", "math", "default"}


def test_low_confidence_goes_to_general_model(fake_mlx):
    # "hmm" matches no example keywords, so it's equally (and weakly) like every intent.
    assert router().route("hmm").decided_by == "examples"  # default threshold 0.4 isn't hit here
    route = router(min_score=0.9).route("hmm")
    assert (route.intent, route.decided_by) == ("default", "low-confidence")


def test_correction_applies_to_that_message_and_persists(fake_mlx, store):
    r = router(store)
    assert r.classify("write javascript code") == "coding"
    r.learn("write javascript code", "default")
    route = r.route("write javascript code")
    assert (route.intent, route.decided_by) == ("default", "feedback")
    assert r.classify("solve the equation") == "math"  # unrelated messages unaffected
    assert router(store).route("write javascript code").decided_by == "feedback"  # survives a restart


def test_correction_does_not_leak_to_dissimilar_messages(fake_mlx, store):
    r = router(store)
    r.learn("python story", "default")
    assert r.route("python code bug function").decided_by == "examples"


def test_feedback_file_is_private_and_well_formed(fake_mlx, store):
    router(store).learn("solve this", "math")
    assert stat.S_IMODE(store.path.stat().st_mode) == 0o600
    assert stat.S_IMODE(store.path.parent.stat().st_mode) == 0o700
    entry = json.loads(store.path.read_text())
    assert (entry["message"], entry["intent"]) == ("solve this", "math") and entry["time"] > 0


def test_unknown_intent_is_rejected(fake_mlx, store):
    with pytest.raises(ValueError, match="Unknown intent"):
        router(store).learn("hi", "poetry")
    assert store.load() == []


def test_damaged_lines_are_skipped(store):
    store.add("ok", "math")
    with open(store.path, "a") as f:
        f.write("not json\n{\"message\": 1}\n")
    assert store.load() == [("ok", "math")]


def test_clear(store):
    store.add("a", "math"), store.add("b", "coding")
    assert store.clear() == 2 and store.load() == []


# ---- terminal chat and CLI ----

def test_wrong_command(fake_mlx, store, capsys):
    r = router(store)
    state = {"last": "write javascript code"}
    handle_command("/wrong default", Memory(), r.pool, r, state)
    assert "noted" in capsys.readouterr().out
    assert r.route("write javascript code").decided_by == "feedback"
    handle_command("/wrong poetry", Memory(), r.pool, r, state)
    assert "Unknown intent" in capsys.readouterr().out
    handle_command("/wrong default", Memory(), r.pool, r, {"last": None})
    assert "nothing to correct" in capsys.readouterr().out


def test_feedback_cli(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(config, "FEEDBACK_FILE", str(tmp_path / "fb.jsonl"))
    main(["feedback", "add", "lol", "default"])
    main(["feedback", "list"])
    out = capsys.readouterr().out
    assert "default  lol" in out and "(1 stored" in out
    main(["feedback", "clear"])
    assert "deleted 1" in capsys.readouterr().out


# ---- API ----

def test_feedback_endpoint_and_decided_by(fake_mlx, store, monkeypatch):
    import threading
    import urllib.error
    import urllib.request

    from boltroute.experts import default_experts
    from boltroute.server import App, build_server
    import boltroute.experts as experts
    from tests.test_server import fake_stream

    monkeypatch.setattr(experts, "stream_generate", fake_stream)
    monkeypatch.setattr(experts, "make_sampler", lambda **kw: None)
    pool = ModelPool()
    app = App(Router(pool, examples=SMALL_EXAMPLES, feedback=store), default_experts(pool))
    httpd = build_server(app, "127.0.0.1", 0, None)
    threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_port}"

    def post(path, body):
        req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def ask(text, model="auto"):
        status, data = post("/v1/chat/completions", {"model": model, "messages": [{"role": "user", "content": text}]})
        assert status == 200, data
        return data["boltroute"]

    try:
        first = ask("write javascript code")
        assert (first["intent"], first["decided_by"]) == ("coding", "examples")
        assert post("/v1/boltroute/feedback", {"message": "write javascript code", "intent": "default"}) == (200, {"stored": True, "intent": "default"})
        field = ask("write javascript code")
        assert (field["intent"], field["decided_by"]) == ("default", "feedback")
        assert ask("write javascript code", model="math")["decided_by"] == "requested"
        assert post("/v1/boltroute/feedback", {"message": "x", "intent": "poetry"})[0] == 400
        assert post("/v1/boltroute/feedback", {"message": "", "intent": "math"})[0] == 400
        assert store.load() == [("write javascript code", "default")]
    finally:
        httpd.shutdown()
        httpd.server_close()
