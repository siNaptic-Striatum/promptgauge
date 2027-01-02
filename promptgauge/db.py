"""SQLite storage. One file (default: promptgauge.db) holds the whole history.

Tables and how they connect:

    prompts(id) <-- runs.prompt_id          a prompt version (name + text + sha)
    models(id)  <-- runs.model_id           provider + model name
    cases(id)   <-- responses.case_id       one test case of one suite
    runs(id)    <-- responses.run_id        one prompt x model x suite execution
    responses(id) <-- scores.response_id    one model answer (case, repeat)
    scores                                   one axis value for one answer, with provenance
    comparisons                              stored A-vs-B results, one row per axis

Open the file yourself any time:  sqlite3 promptgauge.db ".tables"
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone

SCHEMA = """
CREATE TABLE IF NOT EXISTS prompts (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    sha TEXT NOT NULL,
    text TEXT NOT NULL,
    UNIQUE(name, sha)
);
CREATE TABLE IF NOT EXISTS models (
    id INTEGER PRIMARY KEY,
    provider TEXT NOT NULL,
    name TEXT NOT NULL,
    UNIQUE(provider, name)
);
CREATE TABLE IF NOT EXISTS cases (
    id INTEGER PRIMARY KEY,
    suite TEXT NOT NULL,
    case_key TEXT NOT NULL,
    input TEXT NOT NULL,
    spec_json TEXT NOT NULL,          -- expected / answerable / must_not, as JSON
    UNIQUE(suite, case_key)
);
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY,
    created_at TEXT NOT NULL,
    suite TEXT NOT NULL,
    prompt_id INTEGER NOT NULL REFERENCES prompts(id),
    model_id INTEGER NOT NULL REFERENCES models(id),
    repeats INTEGER NOT NULL,
    label TEXT
);
CREATE TABLE IF NOT EXISTS responses (
    id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES runs(id),
    case_id INTEGER NOT NULL REFERENCES cases(id),
    repeat_idx INTEGER NOT NULL,
    output TEXT NOT NULL,
    latency_ms REAL,
    prompt_tokens INTEGER,
    completion_tokens INTEGER
);
CREATE TABLE IF NOT EXISTS scores (
    response_id INTEGER NOT NULL REFERENCES responses(id),
    axis TEXT NOT NULL,
    value REAL NOT NULL,
    provenance TEXT NOT NULL CHECK (provenance IN ('observed', 'proxy', 'provider')),
    PRIMARY KEY (response_id, axis)
);
CREATE TABLE IF NOT EXISTS comparisons (
    id INTEGER PRIMARY KEY,
    created_at TEXT NOT NULL,
    run_a INTEGER NOT NULL REFERENCES runs(id),
    run_b INTEGER NOT NULL REFERENCES runs(id),
    axis TEXT NOT NULL,
    n_cases INTEGER NOT NULL,
    mean_a REAL, mean_b REAL, diff REAL, lo REAL, hi REAL, p_value REAL,
    verdict TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS prompt_versions (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    version INTEGER NOT NULL,         -- 1, 2, 3 ... per prompt name
    sha TEXT NOT NULL,
    text TEXT NOT NULL,
    note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    UNIQUE(name, sha),
    UNIQUE(name, version)
);
CREATE INDEX IF NOT EXISTS idx_responses_run ON responses(run_id);
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect(path: str = "promptgauge.db") -> sqlite3.Connection:
    conn = sqlite3.connect(path, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 30000")
    conn.execute("PRAGMA journal_mode = WAL")
    conn.executescript(SCHEMA)
    return conn


def connect_readonly(path: str = "promptgauge.db") -> sqlite3.Connection:
    """Open an existing database read-only (dashboard, MCP read tools). Writes raise
    sqlite3.OperationalError; a missing file raises instead of creating one."""
    from pathlib import Path
    p = Path(path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"no database at {p}")
    conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True, check_same_thread=False, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 30000")
    return conn


def get_or_create(conn: sqlite3.Connection, table: str, unique: dict, extra: dict | None = None) -> int:
    """Return the id of the row matching `unique`, inserting it (with `extra`) if missing."""
    where = " AND ".join(f"{k} = ?" for k in unique)
    row = conn.execute(f"SELECT id FROM {table} WHERE {where}", tuple(unique.values())).fetchone()
    if row:
        return row["id"]
    cols = {**unique, **(extra or {})}
    cur = conn.execute(
        f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})",
        tuple(cols.values()),
    )
    return cur.lastrowid


def upsert_case(conn: sqlite3.Connection, suite: str, case) -> int:
    spec = json.dumps({"expected": case.expected, "answerable": case.answerable, "must_not": case.must_not,
                       "kind": case.kind, "choices": case.choices, "rubric": case.rubric, "checks": case.checks})
    cid = get_or_create(conn, "cases", {"suite": suite, "case_key": case.id}, {"input": case.input, "spec_json": spec})
    conn.execute("UPDATE cases SET input = ?, spec_json = ? WHERE id = ?", (case.input, spec, cid))
    return cid
