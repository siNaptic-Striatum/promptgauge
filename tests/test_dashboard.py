"""Dashboard and HTML report: badges, intervals, provenance, sample-size warning, auth, read-only."""

import contextlib
import io
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from promptgauge import cli, dashboard, db
from promptgauge.stats import mcnemar_exact, newcombe_paired, paired_binary


@pytest.fixture(scope="module")
def demo_db(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("dash") / "pg.db")
    with contextlib.redirect_stdout(io.StringIO()):
        cli.main(["demo", "--db", path])
    return path


def test_comparison_page_has_every_part(demo_db):
    with contextlib.closing(db.connect_readonly(demo_db)) as conn:
        d = dashboard.comparison_data(conn, 1, 2)
    html = dashboard.render_comparison(d)
    for s in ("OBSERVED", "PROXY", "PROVIDER", "95% interval for B - A", "<svg class=\"iv\"",
              "Meters", "McNemar exact p", "Newcombe", "not model internals"):
        assert s.lower() in html.lower(), s
    for a in d["axes"]:
        assert a["verdict"] in ("B better", "A better", "can't tell") or "neutral" in a["verdict"], a["verdict"]
    corr = next(a for a in d["axes"] if a["axis"] == "correctness")
    if corr["verdict"] == "can't tell" and corr["need_cases"]:
        assert f"{corr['need_cases']} cases" in html and "Sample size" in html


def test_badge_and_chip_classes():
    assert "b-good" in dashboard.verdict_badge("B better")
    assert "b-bad" in dashboard.verdict_badge("A better")
    assert "b-na" in dashboard.verdict_badge("can't tell")
    assert "b-neu" in dashboard.verdict_badge("neutral axis: B higher")
    assert "can&#x27;t tell" in dashboard.verdict_badge("can't tell")  # escaped
    assert "not model internals" in dashboard.prov_chip("proxy").lower()


def test_interval_svg_geometry():
    svg = dashboard.interval_svg(0.1, 0.3, 0.2, 0.5, "B better", width=216)
    # zero at the middle (x=108), interval entirely right of it
    assert 'x1="108.0"' in svg and 'fill="#137a3f"' in svg
    assert 'aria-label="95% interval 0.100 to 0.300, estimate 0.200"' in svg


def test_static_report_cli(demo_db, tmp_path):
    out = tmp_path / "r.html"
    with contextlib.redirect_stdout(io.StringIO()):
        cli.main(["report", "--db", demo_db, "--a", "1", "--b", "2", "--html", str(out)])
    text = out.read_text()
    assert text.startswith("<!doctype html>") and "Run 1 vs run 2" in text
    assert "<script" not in text  # no JS: works offline and under a strict CSP


def test_readonly_connection_refuses_writes(demo_db):
    import sqlite3
    with contextlib.closing(db.connect_readonly(demo_db)) as conn:
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("DELETE FROM runs")
    with pytest.raises(FileNotFoundError):
        db.connect_readonly(demo_db + ".missing")


def _get(url, headers=None):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}), timeout=10) as r:
            return r.status, dict(r.headers), r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read().decode()


def test_dashboard_server_with_token(demo_db):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), dashboard.make_handler(demo_db, "dash-token-123456"))
    server_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    server_thread.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        assert _get(base + "/")[0] == 401
        assert _get(base + "/healthz")[0] == 200
        code, hdrs, body = _get(base + "/", {"Authorization": "Bearer dash-token-123456"})
        assert code == 200 and "Stored runs" in body and "default-src 'none'" in hdrs["Content-Security-Policy"]
        code, _, body = _get(base + "/compare?a=1&b=2&token=dash-token-123456")
        assert code == 200 and "Every axis" in body
        code, hdrs, body = _get(base + "/api/compare?a=1&b=2", {"Authorization": "Bearer dash-token-123456"})
        assert code == 200 and json.loads(body)["run_a"] == 1
        assert _get(base + "/compare?a=1&b=x", {"Authorization": "Bearer dash-token-123456"})[0] == 400
        assert _get(base + "/compare?a=1&b=999", {"Authorization": "Bearer dash-token-123456"})[0] == 400
    finally:
        httpd.shutdown()
        httpd.server_close()
        server_thread.join()


# --- McNemar exact + Newcombe ------------------------------------------------------

def test_mcnemar_exact_values():
    assert mcnemar_exact(0, 0) == 1.0
    # 2 vs 12 flips: 2 * P(X <= 2), X ~ Bin(14, .5) = 2 * 106/16384
    assert mcnemar_exact(2, 12) == pytest.approx(2 * 106 / 16384)
    assert mcnemar_exact(5, 5) == 1.0


def test_newcombe_matches_published_example():
    """Newcombe (1998) Table II example: e=36, f=12, g=2, h=0 gives 0.0569 to 0.3404."""
    lo, hi = newcombe_paired(both=36, a_only=2, b_only=12, neither=0)
    assert lo == pytest.approx(0.0569, abs=1e-3) and hi == pytest.approx(0.3404, abs=1e-3)


def test_paired_binary_counts():
    a = {"c1": [1, 1, 1], "c2": [0, 0, 1], "c3": [1, 0, 0], "c4": [0, 0, 0]}
    b = {"c1": [1, 1, 0], "c2": [1, 1, 1], "c3": [0, 0, 0], "c4": [0, 0, 0]}
    pb = paired_binary(a, b)
    assert (pb.both, pb.a_only, pb.b_only, pb.neither) == (1, 0, 1, 2)
    assert pb.direction == "can't tell" and pb.p_value == 1.0
