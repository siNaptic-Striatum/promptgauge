import sqlite3

from promptgauge import db


def test_connect_enables_wal_and_busy_timeout(tmp_path):
    conn = db.connect(str(tmp_path / "pg.db"))
    assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
    assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 5000
