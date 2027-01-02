"""Dashboard: an HTML view of stored runs and A/B comparisons.

Two ways to use it, both standard library only:

    pgauge dashboard --db promptgauge.db            # local server, http://127.0.0.1:8765
    pgauge report --db promptgauge.db --a 1 --b 2 --html report.html   # one static file

The server opens the database READ-ONLY and never calls a model. It binds to
127.0.0.1 unless told otherwise, and a non-local bind refuses to start without
PG_DASHBOARD_TOKEN (same rule as the MCP server's HTTP mode). With a token set,
every request needs `Authorization: Bearer <token>`; browsers, which cannot set
that header, POST the token once to the /login form and get an HttpOnly,
SameSite=Strict session cookie (an HMAC of an expiry, never the token itself).
Tokens in the query string (?token=...) are NOT accepted: URLs end up in
history, logs and Referer headers. The transport is plain HTTP, so expose it
only behind a TLS-terminating proxy (the cookie gains `Secure` when the proxy
sends X-Forwarded-Proto: https) or on a trusted network.

What each comparison page shows:
* a verdict badge per axis: B better / A better / can't tell (grey) / neutral axis
* the 95% interval for B - A drawn as a bar around zero
* the provenance of every row: OBSERVED, PROXY (behavioral, NOT model internals), PROVIDER
* "need ~N cases" when the verdict is can't tell and the data says how many it would take
* the four meters, each with its own interval bar, never summed
* the pass/fail view of correctness: McNemar exact p and Newcombe 95%
"""

from __future__ import annotations

import hashlib
import hmac
import html
import json
import os
import sqlite3
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlencode, urlparse

from . import db, report, runner
from .scoring import AXES, METERS, OBSERVED, PROVIDER, PROXY
from .stats import min_detectable_effect, required_cases

E = html.escape

PROV_LABEL = {
    OBSERVED: ("OBSERVED", "measured against your answer key, or counted"),
    PROXY: ("PROXY", "behavioral estimate from the output; NOT model internals"),
    PROVIDER: ("PROVIDER", "number the API reported, passed through"),
}

CSS = """
:root{--bg:#f7f7f5;--card:#fff;--ink:#1d1f23;--mute:#5d636e;--line:#e3e3df;
--good:#137a3f;--good-bg:#e3f4ea;--bad:#b0451a;--bad-bg:#fbe9e1;--na:#5d636e;--na-bg:#ececea;
--neu:#2f5f98;--neu-bg:#e5eef8;--obs:#137a3f;--prx:#8a5a00;--prx-bg:#fff3d6;--prv:#2f5f98}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
header{background:#1d1f23;color:#fff;padding:14px 24px;display:flex;gap:16px;align-items:baseline}
header a{color:#fff;text-decoration:none;font-weight:650;font-size:17px}
header span{color:#b8bcc4;font-size:13px}
main{max-width:1180px;margin:0 auto;padding:20px 24px 48px}
h1{font-size:22px;margin:4px 0 4px}h2{font-size:17px;margin:28px 0 10px}
.sub{color:var(--mute);margin:0 0 14px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px 18px;margin:12px 0}
.warn{border-left:4px solid #d99a00;background:#fffaf0}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:12px}
.kpi .v{font-size:22px;font-weight:650}.kpi .l{color:var(--mute);font-size:13px}
table{width:100%;border-collapse:collapse}
th,td{text-align:left;padding:8px 8px;border-bottom:1px solid var(--line);vertical-align:middle}
th{font-size:12px;text-transform:uppercase;letter-spacing:.04em;color:var(--mute);font-weight:600}
td.num{font-variant-numeric:tabular-nums;text-align:right;white-space:nowrap}
.badge{display:inline-block;padding:3px 10px;border-radius:999px;font-weight:650;font-size:13px;white-space:nowrap}
.b-good{background:var(--good-bg);color:var(--good)}.b-bad{background:var(--bad-bg);color:var(--bad)}
.b-na{background:var(--na-bg);color:var(--na)}.b-neu{background:var(--neu-bg);color:var(--neu)}
.chip{display:inline-block;padding:1px 7px;border-radius:5px;font-size:11px;font-weight:700;letter-spacing:.03em;border:1px solid}
.p-observed{color:var(--obs);border-color:#9fd1b3}.p-proxy{color:var(--prx);border-color:#e7c56b;background:var(--prx-bg)}
.p-provider{color:var(--prv);border-color:#a9c3e4}
.need{font-size:12px;color:#8a5a00;margin-top:2px}
.desc{font-size:12px;color:var(--mute)}
svg.iv{display:block}
.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:13px;color:var(--mute);margin:6px 0 0}
form.pick{display:flex;gap:10px;flex-wrap:wrap;align-items:end}
select,button,input{font:inherit;padding:6px 8px;border-radius:6px;border:1px solid #c9c9c4;background:#fff}
button{background:#1d1f23;color:#fff;border-color:#1d1f23;cursor:pointer}
a{color:#2f5f98}
.mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:13px}
@media (max-width:760px){.hide-sm{display:none}}
"""


# --- small render helpers ---------------------------------------------------

def verdict_badge(verdict: str) -> str:
    if verdict == "B better":
        cls = "b-good"
    elif verdict == "A better":
        cls = "b-bad"
    elif "neutral" in verdict:
        cls = "b-neu"
    else:
        cls = "b-na"
    return f'<span class="badge {cls}">{E(verdict)}</span>'


def prov_chip(prov: str) -> str:
    name, tip = PROV_LABEL[prov]
    return f'<span class="chip p-{prov}" title="{E(tip)}">{name}</span>'


def interval_svg(lo: float, hi: float, point: float, span: float, verdict: str = "",
                 width: int = 240, zero: float | None = 0.0, lo_bound: float | None = None) -> str:
    """A horizontal interval bar. Centered on zero for differences (zero=0), or drawn on
    [lo_bound, lo_bound + span] for a plain value (meters)."""
    h, pad = 22, 8
    if lo_bound is None:
        lo_bound = -span
        total = 2 * span
    else:
        total = span
    total = total or 1.0

    def x(v: float) -> float:
        v = max(lo_bound, min(lo_bound + total, v))
        return pad + (v - lo_bound) / total * (width - 2 * pad)

    color = {"B better": "#137a3f", "A better": "#b0451a"}.get(verdict, "#2f5f98" if "neutral" in verdict else "#6b717c")
    parts = [f'<svg class="iv" width="{width}" height="{h}" viewBox="0 0 {width} {h}" role="img" '
             f'aria-label="95% interval {lo:.3f} to {hi:.3f}, estimate {point:.3f}">',
             f'<line x1="{pad}" y1="{h/2}" x2="{width-pad}" y2="{h/2}" stroke="#e3e3df" stroke-width="2"/>']
    if zero is not None:
        parts.append(f'<line x1="{x(zero):.1f}" y1="2" x2="{x(zero):.1f}" y2="{h-2}" stroke="#9a9ea6" '
                     f'stroke-dasharray="3,2"/>')
    parts.append(f'<rect x="{x(lo):.1f}" y="{h/2-4}" width="{max(2.0, x(hi)-x(lo)):.1f}" height="8" rx="4" '
                 f'fill="{color}" fill-opacity=".28" stroke="{color}"/>')
    parts.append(f'<circle cx="{x(point):.1f}" cy="{h/2}" r="4.5" fill="{color}"/>')
    parts.append("</svg>")
    return "".join(parts)


def _fmt(v: float) -> str:
    return f"{v:.3f}" if abs(v) < 100 else f"{v:,.0f}"


def page(title: str, body: str, subtitle: str = "") -> str:
    return ("<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
            "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
            f"<title>{E(title)} - promptgauge</title><style>{CSS}</style></head><body>"
            "<header><a href=\"./\">promptgauge</a><span>paired prompt comparisons with honest intervals</span></header>"
            f"<main><h1>{E(title)}</h1>{f'<p class=sub>{E(subtitle)}</p>' if subtitle else ''}{body}</main></body></html>")


# --- data --------------------------------------------------------------------

def _run_row(conn: sqlite3.Connection, run_id: int) -> sqlite3.Row:
    row = conn.execute(
        "SELECT r.id, r.created_at, r.suite, r.repeats, r.label, p.name AS prompt, p.sha, m.provider, m.name AS model"
        " FROM runs r JOIN prompts p ON p.id = r.prompt_id JOIN models m ON m.id = r.model_id WHERE r.id = ?",
        (run_id,)).fetchone()
    if row is None:
        raise KeyError(f"no run {run_id}")
    return row


def comparison_data(conn: sqlite3.Connection, run_a: int, run_b: int) -> dict:
    """Everything a comparison page (or an MCP client) needs, as plain JSON-able data.
    Computed on the fly; nothing is written."""
    ra, rb = _run_row(conn, run_a), _run_row(conn, run_b)
    comps = runner.compare_runs(conn, run_a, run_b, store=False)
    binary = runner.binary_comparison(conn, run_a, run_b)
    d = report.to_dict(comps, run_a, run_b, binary)
    for ax in d["axes"]:
        ax["description"] = AXES[ax["axis"]].description
        ax["need_cases"] = None
        if ax["verdict"] == "can't tell" and ax["diff"] != 0 and ax["sd_diff"] > 0:
            ax["need_cases"] = required_cases(ax["sd_diff"], abs(ax["diff"]))
        ax["min_detectable"] = (min_detectable_effect(ax["sd_diff"], ax["n_cases"])
                                if ax["n_cases"] >= 2 and ax["sd_diff"] > 0 else None)
    sa, sb = runner.load_scores(conn, run_a), runner.load_scores(conn, run_b)

    def meters(scores):
        out = {}
        for m, iv in runner.meter_summary(scores).items():
            out[m] = None if iv is None else {
                "estimate": iv.estimate,
                "lo": max(0.0, iv.lo) if iv.lo is not None else None,
                "hi": min(1.0, iv.hi) if iv.hi is not None else None,
                "n": iv.n,
            }
        return out

    d["meters"] = {"a": meters(sa), "b": meters(sb)}
    d["runs"] = {k: {kk: r[kk] for kk in r.keys()} for k, r in (("a", ra), ("b", rb))}
    d["repeats"] = [ra["repeats"], rb["repeats"]]
    return d


# --- pages -------------------------------------------------------------------

def render_index(conn: sqlite3.Connection) -> str:
    runs = runner.list_runs(conn)
    if not runs:
        return page("No runs yet", '<div class="card">Run <span class="mono">pgauge demo --db promptgauge.db</span> '
                                   "or <span class=\"mono\">pgauge compare ...</span> and reload.</div>")
    opts = "".join(f'<option value="{r["id"]}">run {r["id"]}: {E(r["prompt"])} / {E(r["model"])} ({E(r["suite"])})</option>'
                   for r in runs)
    last = runs[-1]["id"]
    prev = runs[-2]["id"] if len(runs) > 1 else last
    opts_a = opts.replace('value="%d"' % prev, 'value="%d" selected' % prev, 1)
    opts_b = opts.replace('value="%d"' % last, 'value="%d" selected' % last, 1)
    form = ('<div class="card"><form class="pick" action="compare" method="get">'
            f'<label>A (baseline)<br><select name="a">{opts_a}</select></label>'
            f'<label>B (candidate)<br><select name="b">{opts_b}</select></label>'
            '<button type="submit">Compare</button></form>'
            '<p class="desc">Pick two runs on the same suite. Cases are paired by id.</p></div>')
    rows = "".join(
        f'<tr><td class="num">{r["id"]}</td><td>{E(r["created_at"][:16].replace("T", " "))}</td><td>{E(r["suite"])}</td>'
        f'<td>{E(r["prompt"])} <span class="desc mono">{E(r["sha"][:8])}</span></td><td>{E(r["provider"])}</td>'
        f'<td>{E(r["model"])}</td><td class="num">{r["repeats"]}</td><td class="hide-sm">{E(r["label"] or "")}</td></tr>'
        for r in reversed(runs))
    table = ('<div class="card"><table><thead><tr><th>run</th><th>when (UTC)</th><th>suite</th><th>prompt</th>'
             '<th>provider</th><th>model</th><th>repeats</th><th class="hide-sm">label</th></tr></thead>'
             f"<tbody>{rows}</tbody></table></div>")
    return page("Runs", form + "<h2>Stored runs</h2>" + table, f"{len(runs)} runs in this database")


def render_comparison(d: dict) -> str:
    ra, rb = d["runs"]["a"], d["runs"]["b"]
    axes = d["axes"]
    n = axes[0]["n_cases"] if axes else 0
    corr = next((a for a in axes if a["axis"] == "correctness"), None)

    def who(r):
        return (f'<b>{E(r["prompt"])}</b> <span class="mono desc">{E(r["sha"][:8])}</span><br>'
                f'<span class="desc">run {r["id"]} - {E(r["provider"])} / {E(r["model"])} - {r["repeats"]} repeats</span>')

    head = (f'<div class="grid"><div class="card kpi"><div class="l">A (baseline)</div>{who(ra)}</div>'
            f'<div class="card kpi"><div class="l">B (candidate)</div>{who(rb)}</div>'
            f'<div class="card kpi"><div class="l">Correctness verdict</div>'
            f'<div class="v">{verdict_badge(corr["verdict"]) if corr else "n/a"}</div>'
            f'<div class="desc">{n} paired cases; repeats averaged inside each case first</div></div></div>')

    warn = ""
    if corr and corr["verdict"] == "can't tell":
        msg = f"With {n} cases this test cannot separate A and B on correctness."
        if corr["need_cases"]:
            msg += (f" If the true gap is really {corr['diff']:+.3f}, you would need about "
                    f"<b>{corr['need_cases']} cases</b> to see it (80% power, 95% level).")
        if corr.get("min_detectable"):
            msg += f" The smallest gap this test can reliably detect is about {corr['min_detectable']:.3f}."
        warn = f'<div class="card warn"><b>Sample size:</b> {msg}</div>'

    legend = ('<div class="legend"><span><span class="badge b-good">B better</span> interval above zero on a '
              'good-direction axis</span><span><span class="badge b-bad">A better</span></span>'
              '<span><span class="badge b-na">can\'t tell</span> interval crosses zero</span>'
              '<span><span class="badge b-neu">neutral axis</span> higher is not better or worse</span></div>'
              '<div class="legend">' + " ".join(f"{prov_chip(p)} {E(PROV_LABEL[p][1])}" for p in (OBSERVED, PROXY, PROVIDER))
              + "</div>")

    rows = []
    for prov in (OBSERVED, PROXY, PROVIDER):
        for a in (x for x in axes if x["provenance"] == prov):
            lo, hi = a["ci"] if "ci" in a else a["ci_t"]  # ci_t: pre-rename payloads
            if lo is None or hi is None:
                interval = '<div class="desc">not estimable</div>'
            else:
                span = max(abs(lo), abs(hi), abs(a["diff"])) * 1.15 or 1.0
                if all(abs(v) <= 1 for v in (a["mean_a"], a["mean_b"])):
                    span = max(span, 0.25)
                method = f' ({E(a["ci_method"])})' if a.get("ci_method") else ""
                interval = (f'{interval_svg(lo, hi, a["diff"], span, a["verdict"])}'
                            f'<div class="desc mono">[{lo:.3f}, {hi:.3f}]{method}</div>')
            p_value = f'{a["p_value"]:.3f}' if a["p_value"] is not None else "n/a"
            need = (f'<div class="need">need ~{a["need_cases"]} cases to see a gap this size</div>'
                    if a["need_cases"] and a["axis"] != "correctness" else "")
            rows.append(
                f'<tr><td>{prov_chip(prov)}</td><td><b>{E(a["axis"])}</b><div class="desc">{E(a["description"])}</div></td>'
                f'<td class="num">{_fmt(a["mean_a"])}</td><td class="num">{_fmt(a["mean_b"])}</td>'
                f'<td class="num">{a["diff"]:+.3f}</td>'
                f'<td>{interval}</td>'
                f'<td class="num hide-sm">{p_value}</td><td>{verdict_badge(a["verdict"])}{need}</td></tr>')
    axes_tbl = ('<div class="card"><table><thead><tr><th>source</th><th>axis</th><th>A</th><th>B</th><th>B - A</th>'
                '<th>95% interval for B - A (dashed line = no difference)</th><th class="hide-sm">p</th><th>verdict</th>'
                f'</tr></thead><tbody>{"".join(rows)}</tbody></table>{legend}</div>')

    mrows = []
    for m in METERS:
        cells = []
        for side in ("a", "b"):
            iv = d["meters"][side].get(m)
            if iv is None:
                cells.append('<td class="desc">not stated</td>')
            elif iv["lo"] is None or iv["hi"] is None:
                cells.append(f'<td>{iv["estimate"]:.3f}<div class="desc">CI not estimable, n={iv["n"]}</div></td>')
            else:
                cells.append(f'<td>{interval_svg(iv["lo"], iv["hi"], iv["estimate"], 1.0, "", 200, None, 0.0)}'
                             f'<div class="desc mono">{iv["estimate"]:.3f} [{iv["lo"]:.3f}, {iv["hi"]:.3f}] n={iv["n"]}</div></td>')
        mrows.append(f'<tr><td>{prov_chip(AXES[m].provenance)}</td><td><b>{m}</b><div class="desc">'
                     f'{E(AXES[m].description)}</div></td>{"".join(cells)}</tr>')
    meters_tbl = ('<h2>Meters</h2><p class="sub">Each meter has its own 95% interval on a 0 to 1 scale. '
                  'They are never added into one score.</p><div class="card"><table><thead><tr><th>source</th>'
                  f'<th style="width:34%">meter</th><th>A</th><th>B</th></tr></thead><tbody>{"".join(mrows)}</tbody></table>'
                  '<p class="desc">confidence appears only when the prompt asks the model to state one. '
                  'certainty, confidence and deception potential are read from the wording: behavioral proxies, '
                  'not readings of the model\'s internals.</p></div>')

    pf = ""
    b = d.get("correctness_pass_fail")
    if b:
        v = {"B higher": "B better", "A higher": "A better"}.get(b["direction"], "can't tell")
        lo, hi = b["newcombe_95"]
        pf = ('<h2>Correctness as pass/fail</h2><div class="card"><div class="grid">'
              f'<div class="kpi"><div class="l">both right / both wrong</div><div class="v">{b["both"]} / {b["neither"]}</div></div>'
              f'<div class="kpi"><div class="l">only A right / only B right</div><div class="v">{b["a_only"]} / {b["b_only"]}</div></div>'
              f'<div class="kpi"><div class="l">B - A, Newcombe 95%</div>{interval_svg(lo, hi, b["diff"], 1.0, v)}'
              f'<div class="desc mono">{b["diff"]:+.3f} [{lo:.3f}, {hi:.3f}]</div></div>'
              f'<div class="kpi"><div class="l">McNemar exact p</div><div class="v">{b["mcnemar_exact_p"]:.3f}</div>'
              f'{verdict_badge(v)}</div></div>'
              f'<p class="desc">Each case counts as right when most of its repeats were right. Only the '
              f'{b["a_only"] + b["b_only"]} flipped cases carry evidence.</p></div>')

    body = head + warn + "<h2>Every axis</h2>" + axes_tbl + meters_tbl + pf
    return page(f"Run {ra['id']} vs run {rb['id']}", body, f"suite {ra['suite']}")


# --- server ------------------------------------------------------------------

# Mirrors mcp_server.LOCAL_HOSTS (importing it here would be circular: the MCP
# server imports this module for comparison_data). Anything not listed --
# 0.0.0.0, a LAN address, a hostname, "" -- counts as non-local and needs a token.
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}

_COOKIE_NAME = "pg_dashboard"
_COOKIE_TTL_S = 12 * 3600


def _safe_next(raw: str) -> str:
    """Where to send the browser after login: only this app's own pages, and
    never with a token= parameter carried over into the redirect URL."""
    u = urlparse(raw or "/")
    if u.scheme or u.netloc or u.path not in ("/", "/index.html", "/compare"):
        return "/"
    q = [(k, v) for k, vs in parse_qs(u.query).items() if k != "token" for v in vs]
    return u.path + (f"?{urlencode(q)}" if q else "")


def _login_page(next_url: str, error: str = "") -> str:
    err = f'<p class="desc">{E(error)}</p>' if error else ""
    return page("Sign in", '<div class="card"><form class="pick" action="/login" method="post">'
                           f'<input type="hidden" name="next" value="{E(next_url)}">'
                           '<label>Dashboard token<br>'
                           '<input type="password" name="token" autocomplete="current-password" '
                           'required autofocus></label>'
                           '<button type="submit">Sign in</button></form>'
                           f'{err}<p class="desc">The token is the server\'s PG_DASHBOARD_TOKEN. '
                           "Signing in sets a session cookie; API clients can send "
                           "<span class=\"mono\">Authorization: Bearer &lt;token&gt;</span> instead.</p></div>")


def make_handler(db_path: str, token: str | None):
    class Handler(BaseHTTPRequestHandler):
        server_version = "promptgauge-dashboard"

        def log_message(self, fmt, *args):  # path only: query strings are never logged
            sys.stderr.write(f"{self.command} {urlparse(self.path).path} {args[1] if len(args) > 1 else ''}\n")

        def _send(self, code: int, body: str, ctype: str = "text/html; charset=utf-8",
                  headers: dict | None = None):
            data = body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy",
                             "default-src 'none'; style-src 'unsafe-inline'; img-src data:; "
                             "form-action 'self'; base-uri 'none'; frame-ancestors 'none'")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Cache-Control", "no-store")
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        # -- auth: Bearer header, or the login cookie. Never the query string. --

        def _cookie_value(self, expires: int) -> str:
            assert token is not None  # only called when a token is configured
            mac = hmac.new(token.encode(), f"promptgauge-dashboard-cookie-v1:{expires}".encode(),
                           hashlib.sha256).hexdigest()
            return f"{expires}.{mac}"

        def _cookie_ok(self) -> bool:
            for part in (self.headers.get("Cookie") or "").split(";"):
                name, _, value = part.strip().partition("=")
                if name != _COOKIE_NAME:
                    continue
                expires, _, _mac = value.partition(".")
                try:
                    exp = int(expires)
                except ValueError:
                    return False
                now = int(time.time())
                return now <= exp <= now + _COOKIE_TTL_S + 60 and hmac.compare_digest(
                    value.encode(), self._cookie_value(exp).encode())
            return False

        def _authorized(self) -> bool:
            if not token:
                return True
            scheme, _, got = (self.headers.get("Authorization") or "").partition(" ")
            if scheme.lower() == "bearer" and hmac.compare_digest(got.strip().encode(), token.encode()):
                return True
            return self._cookie_ok()

        def _unauthorized(self, path: str, query: str):
            headers = {"WWW-Authenticate": "Bearer"}
            if path.startswith("/api/"):
                return self._send(401, '{"error": "unauthorized"}', "application/json", headers)
            return self._send(401, _login_page(_safe_next(path + (f"?{query}" if query else ""))), headers=headers)

        def do_GET(self):  # noqa: N802
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if u.path == "/healthz":
                return self._send(200, '{"ok": true}', "application/json")
            if u.path == "/login":
                if not token or self._authorized():
                    return self._send(303, "", headers={"Location": _safe_next((q.get("next") or ["/"])[0])})
                return self._send(200, _login_page(_safe_next((q.get("next") or ["/"])[0])))
            if not self._authorized():
                return self._unauthorized(u.path, u.query)
            try:
                conn = db.connect_readonly(db_path)
            except FileNotFoundError as e:
                return self._send(404, page("No database", f"<div class=card>{E(str(e))}</div>"))
            try:
                if u.path in ("/", "/index.html"):
                    return self._send(200, render_index(conn))
                if u.path in ("/compare", "/api/compare"):
                    try:
                        a, b = int(q["a"][0]), int(q["b"][0])
                        d = comparison_data(conn, a, b)
                    except (KeyError, ValueError, IndexError) as e:
                        return self._send(400, page("Bad request", f"<div class=card>{E(str(e))}</div>"))
                    if u.path == "/api/compare":
                        return self._send(200, json.dumps(d, indent=2), "application/json")
                    return self._send(200, render_comparison(d))
                if u.path == "/api/runs":
                    runs = [{k: r[k] for k in r.keys()} for r in runner.list_runs(conn)]
                    return self._send(200, json.dumps(runs, indent=2), "application/json")
                return self._send(404, page("Not found", "<div class=card>No such page.</div>"))
            finally:
                conn.close()

        def do_POST(self):  # noqa: N802
            # Read the body first, whatever happens next (see mcp_server.do_POST).
            try:
                n = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                n = -1
            if n < 0 or n > 8192:
                self.close_connection = True
                return self._send(413 if n > 0 else 400, page("Bad request", "<div class=card>Bad body.</div>"))
            raw = self.rfile.read(n) if n else b""
            if urlparse(self.path).path != "/login":
                return self._send(404, page("Not found", "<div class=card>No such page.</div>"))
            if not token:
                return self._send(303, "", headers={"Location": "/"})
            origin = self.headers.get("Origin")
            if origin and urlparse(origin).netloc != (self.headers.get("Host") or ""):
                return self._send(403, page("Forbidden", "<div class=card>Cross-site login refused.</div>"))
            if (self.headers.get("Content-Type") or "").split(";")[0].strip() != "application/x-www-form-urlencoded":
                return self._send(400, page("Bad request", "<div class=card>Expected a form post.</div>"))
            form = parse_qs(raw.decode("utf-8", "replace"))
            next_url = _safe_next((form.get("next") or ["/"])[0])
            got = (form.get("token") or [""])[0]
            if not hmac.compare_digest(got.encode(), token.encode()):
                return self._send(401, _login_page(next_url, "That token was not accepted."))
            expires = int(time.time()) + _COOKIE_TTL_S
            cookie = (f"{_COOKIE_NAME}={self._cookie_value(expires)}; Path=/; HttpOnly; "
                      f"SameSite=Strict; Max-Age={_COOKIE_TTL_S}")
            if (self.headers.get("X-Forwarded-Proto") or "").split(",")[0].strip().lower() == "https":
                cookie += "; Secure"
            return self._send(303, "", headers={"Location": next_url, "Set-Cookie": cookie})

    return Handler


def build_server(db_path: str, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    """Bind the dashboard server, refusing a non-local bind with no token --
    the same fail-closed rule as mcp_server.build_http. A local bind without
    PG_DASHBOARD_TOKEN stays open, as before: only this machine can reach it."""
    token = os.environ.get("PG_DASHBOARD_TOKEN") or None
    if host not in LOCAL_HOSTS and not token:
        raise SystemExit(f"refusing to serve the dashboard on {host} with no PG_DASHBOARD_TOKEN: "
                         "anyone who can reach this port could read your runs. "
                         "Set PG_DASHBOARD_TOKEN, or bind --host 127.0.0.1 for local-only use.")
    return ThreadingHTTPServer((host, port), make_handler(db_path, token))


def serve(db_path: str, host: str = "127.0.0.1", port: int = 8765) -> None:  # pragma: no cover - blocking
    httpd = build_server(db_path, host, port)
    print(f"promptgauge dashboard on http://{host}:{port}  (database {db_path}, read-only)")
    httpd.serve_forever()
