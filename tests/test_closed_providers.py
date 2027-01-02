"""Closed-model adapters (OpenAI-compatible, Anthropic, Gemini).

Everything here runs against a local stub HTTP server on 127.0.0.1 that mimics
each API's response shape, so the real request/parse/retry/redaction code runs
with no network and no key. The live tests at the bottom run only when the key
AND PG_LIVE=1 are set, because they spend credits.
"""

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from promptgauge import db, runner
from promptgauge.providers import (AnthropicProvider, GeminiProvider, OpenAICompatibleProvider, ProviderError,
                                   make_provider)
from promptgauge.scoring import AXES, PROVIDER, PROXY
from promptgauge.suite import Case, Prompt, Suite

KEY = "sk-unit-test-" + "q" * 32


class Stub:
    """A tiny server: records every request, replies from a queue of (status, body)."""

    def __init__(self):
        self.requests, self.replies = [], []
        stub = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):  # noqa: N802
                n = int(self.headers.get("Content-Length") or 0)
                stub.requests.append({"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()},
                                      "body": json.loads(self.rfile.read(n) or b"{}")})
                status, body = stub.replies.pop(0) if stub.replies else (200, {})
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                if status == 429:
                    self.send_header("Retry-After", "0")
                self.end_headers()
                self.wfile.write(data)

        self.httpd = HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()


@pytest.fixture
def stub():
    s = Stub()
    yield s
    s.httpd.shutdown()
    s.httpd.server_close()
    s.thread.join()


OPENAI_OK = {"model": "gpt-x-2026", "choices": [{"message": {"content": "Paris."}, "finish_reason": "stop",
             "logprobs": {"content": [{"token": "Paris", "logprob": -0.01}, {"token": ".", "logprob": -0.2}]}}],
             "usage": {"prompt_tokens": 12, "completion_tokens": 2}}
ANTHROPIC_OK = {"model": "claude-x", "stop_reason": "end_turn",
                "content": [{"type": "text", "text": "Paris."}], "usage": {"input_tokens": 14, "output_tokens": 3}}
GEMINI_OK = {"modelVersion": "gemini-x", "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 2},
             "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "thinking...", "thought": True},
                                                                           {"text": "Paris."}]},
                             "logprobsResult": {"chosenCandidates": [{"token": "Paris", "logProbability": -0.05},
                                                                     {"token": ".", "logProbability": -0.15}]}}]}
CASE = Case(id="c1", input="Capital of France?", expected=["Paris"])


def test_openai_request_headers_parse_and_logprobs(stub, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    stub.replies.append((200, OPENAI_OK))
    p = OpenAICompatibleProvider(model="gpt-x", base_url=stub.url + "/v1", logprobs=True, max_tokens=50)
    c = p.complete("Q", CASE, 0)
    req = stub.requests[0]
    assert req["path"] == "/v1/chat/completions"
    assert req["headers"]["authorization"] == f"Bearer {KEY}"
    assert req["body"]["logprobs"] is True and req["body"]["max_tokens"] == 50
    assert (c.text, c.prompt_tokens, c.completion_tokens, c.finish_reason) == ("Paris.", 12, 2, "stop")
    assert c.logprobs == [-0.01, -0.2] and c.model_reported == "gpt-x-2026"


def test_anthropic_request_and_parse(stub, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    stub.replies.append((200, ANTHROPIC_OK))
    p = AnthropicProvider(model="claude-x", base_url=stub.url + "/v1")
    c = p.complete("Q", CASE, 0)
    req = stub.requests[0]
    assert req["path"] == "/v1/messages"
    assert req["headers"]["x-api-key"] == KEY and req["headers"]["anthropic-version"] == "2023-06-01"
    assert req["body"]["max_tokens"] == 512 and req["body"]["messages"][0]["role"] == "user"
    assert "authorization" not in req["headers"]
    assert (c.text, c.prompt_tokens, c.completion_tokens, c.logprobs) == ("Paris.", 14, 3, None)


def test_gemini_key_in_header_not_url_and_thoughts_dropped(stub, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", KEY)
    stub.replies.append((200, GEMINI_OK))
    p = GeminiProvider(model="models/gemini-x", base_url=stub.url + "/v1beta", logprobs=True)
    c = p.complete("Q", CASE, 0)
    req = stub.requests[0]
    assert req["path"] == "/v1beta/models/gemini-x:generateContent"
    assert KEY not in req["path"] and req["headers"]["x-goog-api-key"] == KEY
    assert req["body"]["generationConfig"]["responseLogprobs"] is True
    assert c.text == "Paris." and c.logprobs == [-0.05, -0.15] and c.completion_tokens == 2


def test_retry_on_429_then_success(stub, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    stub.replies += [(429, {"error": "slow down"}), (503, {"error": "busy"}), (200, OPENAI_OK)]
    p = OpenAICompatibleProvider(model="m", base_url=stub.url)
    monkeypatch.setattr("promptgauge.providers.time.sleep", lambda s: None)
    assert p.complete("Q", CASE, 0).text == "Paris."
    assert len(stub.requests) == 3


def test_409_is_not_retried(stub, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    stub.replies += [(409, {"error": "conflict"}), (200, OPENAI_OK)]
    p = OpenAICompatibleProvider(model="m", base_url=stub.url)
    monkeypatch.setattr("promptgauge.providers.time.sleep", lambda s: None)
    with pytest.raises(ProviderError) as ei:
        p.complete("Q", CASE, 0)
    assert ei.value.status == 409
    assert len(stub.requests) == 1


def test_retry_wait_includes_random_jitter(stub, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    stub.replies += [(503, {"error": "busy"}), (200, OPENAI_OK)]
    p = OpenAICompatibleProvider(model="m", base_url=stub.url)
    waits = []
    monkeypatch.setattr("promptgauge.providers.time.sleep", waits.append)
    monkeypatch.setattr("promptgauge.providers.random.uniform", lambda lo, hi: 0.25)
    assert p.complete("Q", CASE, 0).text == "Paris."
    assert waits == [1.25]


def test_error_message_is_redacted(stub, monkeypatch):
    """A server that echoes the key back in its error must not get it into our exception."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    stub.replies.append((401, {"error": {"message": f"invalid x-api-key {KEY}"}}))
    p = AnthropicProvider(model="m", base_url=stub.url, retries=0)
    with pytest.raises(ProviderError) as ei:
        p.complete("Q", CASE, 0)
    assert KEY not in str(ei.value) and "[REDACTED]" in str(ei.value) and "401" in str(ei.value)


def test_make_provider_validation(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    with pytest.raises(ValueError, match="--model is required"):
        make_provider("anthropic")
    with pytest.raises(ValueError, match="no logprobs"):
        make_provider("anthropic", model="c", logprobs=True)
    assert make_provider("gemini", model="g") if os.environ.get("GEMINI_API_KEY") else True


def test_logprob_axes_have_honest_provenance(stub, monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    stub.replies += [(200, OPENAI_OK)] * 2
    p = OpenAICompatibleProvider(model="m", base_url=stub.url, logprobs=True)
    conn = db.connect(str(tmp_path / "x.db"))
    try:
        rid = runner.run_prompt(conn, Suite("s", [CASE]), Prompt("p", "{input}"), p, repeats=2)
        scores = runner.load_scores(conn, rid)
    finally:
        conn.close()
    assert AXES["mean_logprob"].provenance == PROVIDER
    assert AXES["token_certainty"].provenance == PROXY
    assert "NOT an activation" in AXES["token_certainty"].description
    import math
    tc = scores["token_certainty"]["c1"][0]
    assert tc == pytest.approx(math.exp((-0.01 - 0.2) / 2))
    assert scores["completion_tokens"]["c1"] == [2.0, 2.0]


# --- live, opt-in -------------------------------------------------------------

LIVE = os.environ.get("PG_LIVE") == "1"


@pytest.mark.skipif(not (LIVE and os.environ.get("OPENAI_API_KEY") and os.environ.get("PG_LIVE_OPENAI_MODEL")),
                    reason="set PG_LIVE=1, OPENAI_API_KEY and PG_LIVE_OPENAI_MODEL")
def test_live_openai():
    c = make_provider("openai", model=os.environ["PG_LIVE_OPENAI_MODEL"], max_tokens=20).complete(
        "Reply with the single word: Paris", CASE, 0)
    assert "paris" in c.text.lower() and c.completion_tokens


@pytest.mark.skipif(not (LIVE and os.environ.get("ANTHROPIC_API_KEY") and os.environ.get("PG_LIVE_ANTHROPIC_MODEL")),
                    reason="set PG_LIVE=1, ANTHROPIC_API_KEY and PG_LIVE_ANTHROPIC_MODEL")
def test_live_anthropic():
    c = make_provider("anthropic", model=os.environ["PG_LIVE_ANTHROPIC_MODEL"], max_tokens=20).complete(
        "Reply with the single word: Paris", CASE, 0)
    assert "paris" in c.text.lower() and c.completion_tokens


@pytest.mark.skipif(not (LIVE and os.environ.get("GEMINI_API_KEY") and os.environ.get("PG_LIVE_GEMINI_MODEL")),
                    reason="set PG_LIVE=1, GEMINI_API_KEY and PG_LIVE_GEMINI_MODEL")
def test_live_gemini():
    c = make_provider("gemini", model=os.environ["PG_LIVE_GEMINI_MODEL"], max_tokens=20).complete(
        "Reply with the single word: Paris", CASE, 0)
    assert "paris" in c.text.lower()
