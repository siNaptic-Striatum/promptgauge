"""MCP server: protocol, read-only default, write gating, and HTTP bearer/OAuth auth."""

import io
import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from promptgauge import auth, cli, mcp_server

EX = "examples"


@pytest.fixture(scope="module")
def demo_db(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("mcp") / "pg.db")
    import contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        cli.main(["demo", "--db", path])
    return path


def rpc(server, method, params=None, mid=1, principal=None):
    return server.handle({"jsonrpc": "2.0", "id": mid, "method": method, "params": params or {}}, principal)


def call(server, name, args=None, principal=None):
    r = rpc(server, "tools/call", {"name": name, "arguments": args or {}}, principal=principal)
    return r


def test_initialize_and_list_is_read_only_by_default(demo_db):
    s = mcp_server.PromptGaugeMCP(demo_db, allow_write=False)
    init = rpc(s, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t"}})
    assert init["result"]["protocolVersion"] == "2025-06-18"
    assert init["result"]["capabilities"] == {"tools": {"listChanged": False}}
    assert rpc(s, "initialize", {"protocolVersion": "1999-01-01"})["result"]["protocolVersion"] == "2025-06-18"
    assert s.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    tools = {t["name"]: t for t in rpc(s, "tools/list")["result"]["tools"]}
    assert "run_comparison" not in tools
    assert set(tools) == set(mcp_server.READ_TOOLS)
    assert all(t["annotations"]["readOnlyHint"] for t in tools.values())
    r = call(s, "run_comparison", {"suite_path": "x", "prompt_a": "a", "prompt_b": "b"})
    assert r["error"]["code"] == -32602


def test_read_tools_return_data(demo_db):
    s = mcp_server.PromptGaugeMCP(demo_db, allow_write=False)
    runs = call(s, "list_runs", {"limit": 3})["result"]["structuredContent"]
    assert runs["count"] == 3 and runs["runs"][0]["id"] > runs["runs"][1]["id"]
    cmp_ = call(s, "get_comparison", {"run_a": 1, "run_b": 2})["result"]
    assert cmp_["isError"] is False
    d = cmp_["structuredContent"]
    axes = {a["axis"]: a for a in d["axes"]}
    assert axes["correctness"]["verdict"] in ("B better", "A better", "can't tell")
    assert axes["hedging"]["provenance"] == "proxy"
    assert "correctness_pass_fail" in d and "meters" in d
    names = call(s, "list_prompt_versions")["result"]["structuredContent"]["prompts"]
    assert names
    v = call(s, "get_prompt_version", {"name": names[0]})["result"]["structuredContent"]
    assert v["text"] and v["version"] >= 1
    sug = call(s, "suggest_improvements", {"prompt_text": "Answer: {input}", "suite": "demo"})
    assert sug["result"]["structuredContent"]["rule_findings"]
    ax = call(s, "describe_axes")["result"]["structuredContent"]
    assert {a["provenance"] for a in ax["axes"]} == {"observed", "proxy", "provider"}


def test_tool_errors_are_tool_results(demo_db):
    s = mcp_server.PromptGaugeMCP(demo_db, allow_write=False)
    r = call(s, "get_comparison", {"run_a": 1, "run_b": 99999})["result"]
    assert r["isError"] is True and "no run 99999" in r["content"][0]["text"]
    r = call(s, "get_comparison", {"run_a": 1})["result"]
    assert r["isError"] is True and "bad arguments" in r["content"][0]["text"]
    assert rpc(s, "nope")["error"]["code"] == -32601


def test_read_only_server_cannot_write_the_database(demo_db):
    import hashlib
    before = hashlib.sha256(Path(demo_db).read_bytes()).hexdigest()
    s = mcp_server.PromptGaugeMCP(demo_db, allow_write=False)
    for name, args in [("list_runs", {}), ("get_comparison", {"run_a": 1, "run_b": 2}), ("describe_axes", {})]:
        call(s, name, args)
    assert hashlib.sha256(Path(demo_db).read_bytes()).hexdigest() == before


def test_write_tool_gating(tmp_path):
    db = str(tmp_path / "w.db")
    s = mcp_server.PromptGaugeMCP(db, allow_write=True, root=EX, allowed_providers=set())
    assert "run_comparison" in {t["name"] for t in rpc(s, "tools/list")["result"]["tools"]}
    ok = call(s, "run_comparison", {"suite_path": "suite_small.json", "prompt_a": "Answer: {input}",
                                    "prompt_b": "You are careful. If unsure say you don't know.\n{input}",
                                    "repeats": 2})["result"]
    assert ok["isError"] is False and ok["structuredContent"]["runs"]["a"]["provider"] == "mock"
    bad = call(s, "run_comparison", {"suite_path": "../README.md", "prompt_a": "a", "prompt_b": "b"})["result"]
    assert bad["isError"] and "inside" in bad["content"][0]["text"]
    paid = call(s, "run_comparison", {"suite_path": "suite_small.json", "prompt_a": "a", "prompt_b": "b",
                                      "provider": "openai", "model": "x"})["result"]
    assert paid["isError"] and "not allowed" in paid["content"][0]["text"]


def test_scope_checks(demo_db):
    s = mcp_server.PromptGaugeMCP(demo_db, allow_write=True, root=EX)
    reader = auth.Principal("u", {auth.READ_SCOPE})
    assert call(s, "list_runs", principal=reader)["result"]["isError"] is False
    r = call(s, "run_comparison", {"suite_path": "suite_small.json", "prompt_a": "a", "prompt_b": "b"},
             principal=reader)
    assert r["error"]["code"] == -32001 and "promptgauge:write" in r["error"]["message"]
    nobody = auth.Principal("u", set())
    assert call(s, "list_runs", principal=nobody)["error"]["code"] == -32001


def test_stdio_transport(demo_db):
    s = mcp_server.PromptGaugeMCP(demo_db, allow_write=False)
    lines = [json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}}),
             json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
             "not json",
             json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})]
    out = io.StringIO()
    mcp_server.serve_stdio(s, io.StringIO("\n".join(lines) + "\n"), out)
    replies = [json.loads(x) for x in out.getvalue().splitlines()]
    assert [r.get("id") for r in replies] == [1, None, 2]
    assert replies[0]["result"]["protocolVersion"] == "2025-03-26"
    assert replies[1]["error"]["code"] == -32700


# --- HTTP ------------------------------------------------------------------------

def _serve(server, monkeypatch, **env):
    for k in ("PG_MCP_TOKENS", "PG_OAUTH_ISSUER", "PG_OAUTH_AUDIENCE", "PG_MCP_INSECURE_NO_AUTH",
              "PG_MCP_ALLOWED_ORIGINS", "PG_MCP_TOKENS_FILE"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    httpd = mcp_server.build_http(server, "127.0.0.1", 0, public_url="http://127.0.0.1/mcp")
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    httpd.test_server_thread = thread
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}"


def _close_server(httpd):
    httpd.shutdown()
    httpd.server_close()
    httpd.test_server_thread.join()


def post(url, body, headers=None):
    req = urllib.request.Request(url + "/mcp", data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json",
                                          "Accept": "application/json, text/event-stream", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, dict(r.headers), json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), json.loads(e.read() or b"null")


INIT = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}}


def test_http_refuses_to_start_without_auth(demo_db, monkeypatch):
    s = mcp_server.PromptGaugeMCP(demo_db, allow_write=False)
    for k in ("PG_MCP_TOKENS", "PG_OAUTH_ISSUER", "PG_MCP_INSECURE_NO_AUTH"):
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(SystemExit, match="needs auth"):
        mcp_server.build_http(s, "127.0.0.1", 0)
    monkeypatch.setenv("PG_MCP_INSECURE_NO_AUTH", "1")
    with pytest.raises(SystemExit, match="only allowed"):
        mcp_server.build_http(s, "0.0.0.0", 0)


def test_http_static_token(demo_db, monkeypatch):
    s = mcp_server.PromptGaugeMCP(demo_db, allow_write=False)
    httpd, url = _serve(s, monkeypatch, PG_MCP_TOKENS="tok-aaaaaaaaaaaa,tok-bbbbbbbbbbbb")
    try:
        code, hdrs, body = post(url, INIT)
        assert code == 401 and 'resource_metadata="http://127.0.0.1/.well-known/oauth-protected-resource"' \
            in hdrs["WWW-Authenticate"]
        code, hdrs, body = post(url, INIT, {"Authorization": "Bearer wrong-token-value"})
        assert code == 401 and 'error="invalid_token"' in hdrs["WWW-Authenticate"]
        code, hdrs, body = post(url, INIT, {"Authorization": "Bearer tok-bbbbbbbbbbbb"})
        assert code == 200 and body["result"]["serverInfo"]["name"] == "promptgauge" and hdrs.get("Mcp-Session-Id")
        code, _, body = post(url, {"jsonrpc": "2.0", "method": "notifications/initialized"},
                             {"Authorization": "Bearer tok-aaaaaaaaaaaa"})
        assert code == 202
        code, _, body = post(url, {"jsonrpc": "2.0", "id": 5, "method": "tools/call",
                                   "params": {"name": "list_runs", "arguments": {"limit": 1}}},
                             {"Authorization": "Bearer tok-aaaaaaaaaaaa"})
        assert code == 200 and body["result"]["structuredContent"]["count"] == 1
        code, _, _ = post(url, INIT, {"Authorization": "Bearer tok-aaaaaaaaaaaa", "Origin": "https://evil.example"})
        assert code == 403
        with urllib.request.urlopen(url + "/.well-known/oauth-protected-resource") as r:
            meta = json.loads(r.read())
        assert meta["resource"] == "http://127.0.0.1/mcp" and "promptgauge:read" in meta["scopes_supported"]
    finally:
        _close_server(httpd)


# --- JWT / OAuth (Auth0-style) ------------------------------------------------------

try:
    import jwt
except ImportError:  # the non-JWT tests above still run without the [auth] extra
    jwt = None
needs_jwt = pytest.mark.skipif(jwt is None, reason="JWT tests need PyJWT[crypto] (pip install '.[auth]')")


@pytest.fixture(scope="module")
def rsa_keys():
    if jwt is None:
        pytest.skip("needs PyJWT[crypto]")
    from cryptography.hazmat.primitives.asymmetric import rsa
    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pub_jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(priv.public_key()))
    pub_jwk.update({"kid": "k1", "use": "sig", "alg": "RS256"})
    other = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return priv, {"keys": [pub_jwk]}, other


ISS = "https://tenant.example.auth0.com/"
AUD = "https://promptgauge.example.com/mcp"


def make_token(priv, kid="k1", **over):
    now = int(time.time())
    claims = {"iss": ISS, "aud": AUD, "sub": "auth0|abc", "iat": now, "exp": now + 600,
              "scope": "openid promptgauge:read"}
    claims.update(over)
    claims = {k: v for k, v in claims.items() if v is not None}
    return jwt.encode(claims, priv, algorithm="RS256", headers={"kid": kid})


@needs_jwt
def test_jwt_verifier(rsa_keys):
    priv, jwks, other = rsa_keys
    v = auth.JWTVerifier(ISS, AUD, jwks=jwks)
    p = v.verify(make_token(priv))
    assert p.subject == "auth0|abc" and auth.READ_SCOPE in p.scopes
    p = v.verify(make_token(priv, scope=None, permissions=["promptgauge:read", "promptgauge:write"]))
    assert auth.WRITE_SCOPE in p.scopes  # Auth0 RBAC puts scopes in `permissions`
    for bad, why in [(make_token(priv, aud="https://other-api"), "audience"),
                     (make_token(priv, iss="https://evil/"), "issuer"),
                     (make_token(priv, exp=int(time.time()) - 3600), "expired"),
                     (make_token(other), "Signature"),
                     (make_token(priv, kid="nope"), "signing key"),
                     ("not.a.jwt", "malformed")]:
        with pytest.raises(auth.AuthError) as ei:
            v.verify(bad)
        assert why.lower() in ei.value.description.lower(), (why, ei.value.description)
    # alg=none and HS256 (key-confusion) are refused
    none_tok = jwt.encode({"iss": ISS, "aud": AUD, "exp": int(time.time()) + 60}, None, algorithm="none")
    with pytest.raises(auth.AuthError, match="not allowed"):
        v.verify(none_tok)


@needs_jwt
def test_jwt_over_http_with_scopes(demo_db, rsa_keys, monkeypatch):
    priv, jwks, _ = rsa_keys
    monkeypatch.setattr(auth.JWTVerifier, "_get_json", staticmethod(lambda url: jwks))
    s = mcp_server.PromptGaugeMCP(demo_db, allow_write=True, root=EX)
    httpd, url = _serve(s, monkeypatch, PG_OAUTH_ISSUER=ISS, PG_OAUTH_AUDIENCE=AUD)
    try:
        read_tok = make_token(priv)
        code, _, body = post(url, INIT, {"Authorization": f"Bearer {read_tok}"})
        assert code == 200
        code, hdrs, body = post(url, {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
            "name": "run_comparison", "arguments": {"suite_path": "suite_small.json", "prompt_a": "a", "prompt_b": "b"}}},
            {"Authorization": f"Bearer {read_tok}"})
        assert code == 403 and 'error="insufficient_scope"' in hdrs["WWW-Authenticate"]
        code, _, _ = post(url, INIT, {"Authorization": f"Bearer {make_token(priv, aud='https://another-api')}"})
        assert code == 401
        with urllib.request.urlopen(url + "/.well-known/oauth-protected-resource") as r:
            assert json.loads(r.read())["authorization_servers"] == [ISS]
    finally:
        _close_server(httpd)


def test_http_keepalive_after_401(demo_db, monkeypatch):
    """A refused request's body must be drained, or it poisons the next request on the same connection."""
    import http.client
    s = mcp_server.PromptGaugeMCP(demo_db, allow_write=False)
    httpd, url = _serve(s, monkeypatch, PG_MCP_TOKENS="tok-cccccccccccc")
    try:
        conn = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=10)
        body = json.dumps(INIT)
        conn.request("POST", "/mcp", body, {"Content-Type": "application/json"})
        r = conn.getresponse(); r.read()
        assert r.status == 401
        conn.request("POST", "/mcp", body, {"Content-Type": "application/json", "Authorization": "Bearer tok-cccccccccccc"})
        r = conn.getresponse()
        assert r.status == 200 and json.loads(r.read())["result"]["serverInfo"]["name"] == "promptgauge"
        conn.close()
    finally:
        _close_server(httpd)
