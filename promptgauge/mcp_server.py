"""promptgauge as an MCP server.

Transports (no MCP SDK needed; JSON-RPC 2.0 over the standard library):

    pgauge mcp --db promptgauge.db                       # stdio: for Claude Desktop, Cursor, ...
    pgauge mcp --db promptgauge.db --http --port 8766    # Streamable HTTP at /mcp (JSON responses)

Read-only by default, like the OpenAPI-to-MCP bridge: the database is opened with
mode=ro and only read tools are listed. The one write tool, run_comparison, is
listed only when PG_MCP_ALLOW_WRITE=1. It runs the mock provider unless the
provider is named in PG_MCP_ALLOW_PROVIDERS (e.g. "openai,anthropic"), because a
real provider spends your credits. Its suite path must sit under PG_MCP_ROOT.

Auth: stdio has none (the client started the process; it is already you). HTTP
needs a bearer token (see auth.py) unless it is bound to localhost and
PG_MCP_INSECURE_NO_AUTH=1 is set. Requests with a browser Origin that is not in
PG_MCP_ALLOWED_ORIGINS are refused (DNS-rebinding protection).

No tool result ever contains an API key: keys are not stored, and every error
message goes through keys.redact().
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
import uuid
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from . import __version__, auth, dashboard, db, enhancer, history_hints, keys, runner, versions
from .providers import PROVIDERS, make_provider
from .scoring import AXES, METERS
from .suite import Prompt, load_suite

PROTOCOL_VERSIONS = ["2025-06-18", "2025-03-26", "2024-11-05"]
MAX_REPEATS = 5


def _flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _obj(props: dict, required: list[str] | None = None) -> dict:
    return {"type": "object", "properties": props, "required": required or [], "additionalProperties": False}


READ_TOOLS = {
    "list_runs": {
        "description": "List stored runs (id, time, suite, prompt name and sha, provider, model, repeats), newest first.",
        "inputSchema": _obj({"limit": {"type": "integer", "minimum": 1, "maximum": 500, "default": 50}}),
    },
    "get_comparison": {
        "description": ("Paired A/B comparison of two stored runs: per axis the means, B-A with a 95% interval, "
                        "the verdict (B better / A better / can't tell), provenance (observed / proxy / provider), "
                        "'need ~N cases' when inconclusive, the four meters with intervals, and McNemar + "
                        "Newcombe on pass/fail correctness. Proxy axes are behavioral estimates, not model internals."),
        "inputSchema": _obj({"run_a": {"type": "integer"}, "run_b": {"type": "integer"}}, ["run_a", "run_b"]),
    },
    "list_prompt_versions": {
        "description": "Saved versions of a prompt (version number, sha, time, note). Omit name to list prompt names.",
        "inputSchema": _obj({"name": {"type": "string"}}),
    },
    "get_prompt_version": {
        "description": "The text of one saved prompt version. ref is 'latest', 'v3', '3' or a sha prefix.",
        "inputSchema": _obj({"name": {"type": "string"}, "ref": {"type": "string", "default": "latest"}}, ["name"]),
    },
    "suggest_improvements": {
        "description": ("Rule-based findings for a prompt (missing role, format, uncertainty handling, ...) with "
                        "lettered options, plus, if suite is given, lines from earlier prompts on that suite that "
                        "went with higher scores and are missing here (correlation, not proof of cause). "
                        "Calls no model."),
        "inputSchema": _obj({"prompt_text": {"type": "string"}, "suite": {"type": "string"},
                             "axis": {"type": "string", "default": "correctness"}}, ["prompt_text"]),
    },
    "describe_axes": {
        "description": "What every score means and where it comes from (observed / proxy / provider).",
        "inputSchema": _obj({}),
    },
}

WRITE_TOOLS = {
    "run_comparison": {
        "description": ("Run prompt A and prompt B on a suite and return the comparison. Uses the mock provider "
                        "unless the server allows a real one (PG_MCP_ALLOW_PROVIDERS); real providers spend credits."),
        "inputSchema": _obj({
            "suite_path": {"type": "string", "description": "path under the server's PG_MCP_ROOT"},
            "prompt_a": {"type": "string"}, "prompt_b": {"type": "string"},
            "name_a": {"type": "string", "default": "A"}, "name_b": {"type": "string", "default": "B"},
            "provider": {"type": "string", "enum": PROVIDERS, "default": "mock"},
            "model": {"type": "string"},
            "repeats": {"type": "integer", "minimum": 1, "maximum": MAX_REPEATS, "default": 3},
        }, ["suite_path", "prompt_a", "prompt_b"]),
    },
}


class ToolError(Exception):
    pass


class PromptGaugeMCP:
    """Protocol-level handler: one JSON-RPC message in, one response (or None) out."""

    def __init__(self, db_path: str, allow_write: bool | None = None, root: str | None = None,
                 allowed_providers: set[str] | None = None, max_cases: int | None = None):
        self.db_path = db_path
        self.allow_write = _flag("PG_MCP_ALLOW_WRITE") if allow_write is None else allow_write
        self.root = Path(root or os.environ.get("PG_MCP_ROOT") or os.getcwd()).resolve()
        env_prov = {p.strip() for p in os.environ.get("PG_MCP_ALLOW_PROVIDERS", "").split(",") if p.strip()}
        self.allowed_providers = {"mock"} | (allowed_providers if allowed_providers is not None else env_prov)
        self.max_cases = max_cases or int(os.environ.get("PG_MCP_MAX_CASES", "50"))

    # -- catalogue --
    def tools(self) -> dict:
        return {**READ_TOOLS, **(WRITE_TOOLS if self.allow_write else {})}

    def tool_list(self) -> list[dict]:
        out = []
        for name, spec in self.tools().items():
            ro = name in READ_TOOLS
            out.append({"name": name, **spec,
                        "annotations": {"readOnlyHint": ro, "destructiveHint": False,
                                        "openWorldHint": not ro, "idempotentHint": ro}})
        return out

    # -- db --
    def _ro(self) -> sqlite3.Connection:
        try:
            return db.connect_readonly(self.db_path)
        except FileNotFoundError:
            raise ToolError(f"no database at {self.db_path}; run `pgauge demo --db {self.db_path}` or a compare first")

    # -- tools --
    def t_list_runs(self, limit: int = 50) -> dict:
        conn = self._ro()
        try:
            run_rows = runner.list_runs(conn)
        finally:
            conn.close()
        rows = [{k: r[k] for k in r.keys()} for r in reversed(run_rows)][: max(1, min(500, int(limit)))]
        return {"runs": rows, "count": len(rows)}

    def t_get_comparison(self, run_a: int, run_b: int) -> dict:
        conn = self._ro()
        try:
            return dashboard.comparison_data(conn, int(run_a), int(run_b))
        except KeyError as e:
            raise ToolError(str(e).strip("'\""))
        finally:
            conn.close()

    def t_list_prompt_versions(self, name: str | None = None) -> dict:
        conn = self._ro()
        try:
            if not name:
                names = [r[0] for r in conn.execute("SELECT DISTINCT name FROM prompt_versions ORDER BY name")]
                return {"prompts": names}
            vs = versions.list_versions(conn, name)
        finally:
            conn.close()
        return {"name": name, "versions": [{"version": v.version, "sha": v.sha, "created_at": v.created_at,
                                            "note": v.note} for v in vs]}

    def t_get_prompt_version(self, name: str, ref: str = "latest") -> dict:
        conn = self._ro()
        try:
            v = versions.get(conn, name, ref)
        except KeyError as e:
            raise ToolError(str(e).strip("'\""))
        finally:
            conn.close()
        return {"name": v.name, "version": v.version, "sha": v.sha, "created_at": v.created_at,
                "note": v.note, "text": v.text}

    def t_suggest_improvements(self, prompt_text: str, suite: str | None = None, axis: str = "correctness") -> dict:
        findings = [asdict(f) for f in enhancer.analyze(prompt_text)]
        hist = []
        if suite:
            conn = self._ro()
            try:
                hist = [asdict(f) for f in history_hints.suggest_from_history(conn, suite, prompt_text, axis)]
            finally:
                conn.close()
        return {"rule_findings": findings, "history_findings": hist,
                "note": "history findings show lines that went with higher scores, not that they caused them"}

    def t_describe_axes(self) -> dict:
        return {"axes": [{"name": a.name, "provenance": a.provenance, "direction": a.direction,
                          "meter": a.name in METERS, "description": a.description} for a in AXES.values()],
                "provenance": {"observed": "measured against your answer key, or counted",
                               "proxy": "behavioral estimate read from outputs; never model internals",
                               "provider": "numbers the API reported"}}

    def _safe_path(self, p: str) -> Path:
        path = (self.root / p).resolve()
        if path != self.root and self.root not in path.parents:
            raise ToolError(f"suite_path must be inside {self.root}")
        if not path.is_file():
            raise ToolError(f"no suite file at {p}")
        return path

    def t_run_comparison(self, suite_path: str, prompt_a: str, prompt_b: str, name_a: str = "A",
                         name_b: str = "B", provider: str = "mock", model: str | None = None,
                         repeats: int = 3) -> dict:
        if not self.allow_write:
            raise ToolError("run_comparison is disabled (set PG_MCP_ALLOW_WRITE=1 on the server)")
        if provider not in self.allowed_providers:
            raise ToolError(f"provider {provider!r} is not allowed on this server "
                            f"(allowed: {', '.join(sorted(self.allowed_providers))}; see PG_MCP_ALLOW_PROVIDERS)")
        repeats = max(1, min(MAX_REPEATS, int(repeats)))
        suite = load_suite(self._safe_path(suite_path))
        if len(suite.cases) > self.max_cases:
            raise ToolError(f"suite has {len(suite.cases)} cases; this server allows {self.max_cases} (PG_MCP_MAX_CASES)")
        ak = {c.id: c.answer_key for c in suite.cases if c.answer_key}
        pa, pb = Prompt(name=name_a, text=prompt_a.strip()), Prompt(name=name_b, text=prompt_b.strip())
        conn = db.connect(self.db_path)
        try:
            ra = runner.run_prompt(conn, suite, pa, make_provider(provider, model=model, answer_key=ak, seed=0),
                                   repeats, "mcp")
            rb = runner.run_prompt(conn, suite, pb, make_provider(provider, model=model, answer_key=ak, seed=1),
                                   repeats, "mcp")
            versions.record(conn, pa.name, pa.text, note="via MCP")
            versions.record(conn, pb.name, pb.text, note="via MCP")
            return dashboard.comparison_data(conn, ra, rb)
        finally:
            conn.close()

    # -- protocol --
    def call_tool(self, name: str, args: dict, principal: auth.Principal | None = None) -> dict:
        if name not in self.tools():
            raise ToolError(f"unknown tool {name!r}")
        if principal is not None:
            need = auth.READ_SCOPE if name in READ_TOOLS else auth.WRITE_SCOPE
            if need not in principal.scopes:
                raise PermissionError(need)
        fn = getattr(self, "t_" + name)
        try:
            result = fn(**(args or {}))
        except TypeError as e:
            raise ToolError(f"bad arguments for {name}: {e}")
        return result

    def handle(self, msg: dict, principal: auth.Principal | None = None) -> dict | None:
        mid = msg.get("id")
        method = msg.get("method")
        if msg.get("jsonrpc") != "2.0" or not isinstance(method, str):
            return _err(mid, -32600, "invalid request") if mid is not None else None
        if mid is None:  # notification (e.g. notifications/initialized): no reply
            return None
        params = msg.get("params") or {}
        if method == "initialize":
            asked = params.get("protocolVersion")
            ver = asked if asked in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0]
            return _ok(mid, {
                "protocolVersion": ver,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "promptgauge", "version": __version__},
                "instructions": ("Compare prompts with paired statistics. Verdicts are B better / A better / "
                                 "can't tell. Proxy scores are behavioral estimates, never model internals. "
                                 + ("run_comparison is enabled." if self.allow_write else "Read-only.")),
            })
        if method == "ping":
            return _ok(mid, {})
        if method == "tools/list":
            return _ok(mid, {"tools": self.tool_list()})
        if method == "tools/call":
            name = params.get("name", "")
            try:
                result = self.call_tool(name, params.get("arguments") or {}, principal)
            except PermissionError as e:
                return _err(mid, -32001, f"insufficient_scope: this tool needs {e.args[0]}")
            except ToolError as e:
                if str(e).startswith("unknown tool"):
                    return _err(mid, -32602, str(e))
                return _ok(mid, _content({"error": keys.redact(str(e))}, is_error=True))
            except Exception as e:  # a tool failed: report it as a tool error, redacted
                return _ok(mid, _content({"error": keys.redact(f"{type(e).__name__}: {e}")}, is_error=True))
            return _ok(mid, _content(result))
        if method in ("resources/list", "prompts/list"):
            return _ok(mid, {method.split("/")[0]: []})
        return _err(mid, -32601, f"method not found: {method}")


def _ok(mid, result) -> dict:
    return {"jsonrpc": "2.0", "id": mid, "result": result}


def _err(mid, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": mid, "error": {"code": code, "message": keys.redact(message)}}


def _content(obj: dict, is_error: bool = False) -> dict:
    text = keys.redact(json.dumps(obj, indent=2, default=str))
    out = {"content": [{"type": "text", "text": text}], "isError": is_error}
    if not is_error:
        out["structuredContent"] = json.loads(text)
    return out


def _dispatch(server: PromptGaugeMCP, payload, principal=None):
    if isinstance(payload, list):  # JSON-RPC batch (2025-03-26 clients may send one)
        replies = [r for r in (server.handle(m, principal) if isinstance(m, dict) else _err(None, -32600, "invalid")
                               for m in payload) if r is not None]
        return replies or None
    if not isinstance(payload, dict):
        return _err(None, -32600, "invalid request")
    return server.handle(payload, principal)


# --- stdio -------------------------------------------------------------------

def serve_stdio(server: PromptGaugeMCP, stdin=None, stdout=None) -> None:
    """Newline-delimited JSON-RPC on stdin/stdout. Nothing but JSON-RPC goes to stdout."""
    stdin, stdout = stdin or sys.stdin, stdout or sys.stdout
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            reply = _err(None, -32700, "parse error")
        else:
            reply = _dispatch(server, payload)
        if reply is not None:
            stdout.write(json.dumps(reply) + "\n")
            stdout.flush()


# --- Streamable HTTP -----------------------------------------------------------

LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


def make_http_handler(server: PromptGaugeMCP, verifier, public_url: str, allowed_origins: set[str],
                      require_auth: bool):
    meta_url = public_url.rstrip("/").rsplit("/mcp", 1)[0] + "/.well-known/oauth-protected-resource"

    class Handler(BaseHTTPRequestHandler):
        server_version = "promptgauge-mcp"
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # never log headers (they hold tokens)
            sys.stderr.write(f"{self.command} {urlparse(self.path).path} {args[1] if len(args) > 1 else ''}\n")

        def _send(self, code: int, obj=None, headers: dict | None = None):
            data = b"" if obj is None else json.dumps(obj).encode("utf-8")
            self.send_response(code)
            if obj is not None:
                self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if data:
                self.wfile.write(data)

        def _origin_ok(self) -> bool:
            origin = self.headers.get("Origin")
            return origin is None or origin in allowed_origins

        def _principal(self):
            if not require_auth:
                return None, None
            try:
                token = auth.bearer_from_header(self.headers.get("Authorization"))
                return verifier.verify(token), None
            except auth.AuthError as e:
                return None, e

        def do_GET(self):  # noqa: N802
            path = urlparse(self.path).path
            if path.startswith("/.well-known/oauth-protected-resource"):
                return self._send(200, auth.protected_resource_metadata(public_url))
            if path == "/healthz":
                return self._send(200, {"ok": True})
            if path == "/mcp":  # no server-initiated stream in this server
                return self._send(405, {"error": "use POST"}, {"Allow": "POST"})
            return self._send(404, {"error": "not found"})

        def do_DELETE(self):  # noqa: N802 - session end: nothing to clean up
            return self._send(204 if urlparse(self.path).path == "/mcp" else 404)

        def do_POST(self):  # noqa: N802
            # Read the body first, whatever happens next: an unread body on a keep-alive
            # connection would be parsed as the next request.
            try:
                n = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                n = -1
            if n < 0 or n > 2_000_000:
                self.close_connection = True
                return self._send(413 if n > 0 else 400, {"error": "bad or too large Content-Length"})
            raw = self.rfile.read(n) if n else b""
            if urlparse(self.path).path != "/mcp":
                return self._send(404, {"error": "not found"})
            if not self._origin_ok():
                return self._send(403, {"error": "origin not allowed"})
            principal, err = self._principal()
            if err is not None:
                return self._send(err.status if err.status != 500 else 401, {"error": err.error,
                                  "error_description": err.description},
                                  {"WWW-Authenticate": auth.www_authenticate(meta_url, err, auth.READ_SCOPE)})
            try:
                payload = json.loads(raw.decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                return self._send(400, _err(None, -32700, "parse error"))
            reply = _dispatch(server, payload, principal)
            if reply is None:  # notifications / responses only
                return self._send(202)
            hdrs = {}
            if isinstance(payload, dict) and payload.get("method") == "initialize":
                hdrs["Mcp-Session-Id"] = uuid.uuid4().hex
            # A scope failure on a tool call: 403 + WWW-Authenticate, as RFC 6750 says.
            if isinstance(reply, dict) and reply.get("error", {}).get("code") == -32001:
                hdrs["WWW-Authenticate"] = auth.www_authenticate(
                    meta_url, auth.AuthError("insufficient_scope", reply["error"]["message"], 403), auth.WRITE_SCOPE)
                return self._send(403, reply, hdrs)
            return self._send(200, reply, hdrs)

    return Handler


def build_http(server: PromptGaugeMCP, host: str = "127.0.0.1", port: int = 8766,
               public_url: str | None = None) -> ThreadingHTTPServer:
    verifier = auth.verifier_from_env()
    insecure = _flag("PG_MCP_INSECURE_NO_AUTH")
    if not verifier and not insecure:
        raise SystemExit("HTTP mode needs auth: set PG_MCP_TOKENS, or PG_OAUTH_ISSUER + PG_OAUTH_AUDIENCE. "
                         "For a local test only, PG_MCP_INSECURE_NO_AUTH=1 with --host 127.0.0.1.")
    if insecure and not verifier and host not in LOCAL_HOSTS:
        raise SystemExit("PG_MCP_INSECURE_NO_AUTH=1 is only allowed on 127.0.0.1/localhost")
    public_url = public_url or os.environ.get("PG_MCP_PUBLIC_URL") or f"http://{host}:{port}/mcp"
    origins = {o.strip() for o in os.environ.get("PG_MCP_ALLOWED_ORIGINS", "").split(",") if o.strip()}
    handler = make_http_handler(server, verifier, public_url, origins, require_auth=bool(verifier))
    return ThreadingHTTPServer((host, port), handler)


def serve_http(server: PromptGaugeMCP, host: str, port: int, public_url: str | None = None) -> None:  # pragma: no cover
    httpd = build_http(server, host, port, public_url)
    print(f"promptgauge MCP (Streamable HTTP) on http://{host}:{port}/mcp  "
          f"[{'read-write' if server.allow_write else 'read-only'}]", file=sys.stderr)
    httpd.serve_forever()
