"""Prompt versioning: every distinct text of a prompt name gets a number, a timestamp and a note.

    pgauge version save prompts/improved.txt --note "added the I-don't-know line"
    pgauge version list improved
    pgauge version diff improved v1 v2
    pgauge version show improved v2 > old.txt      # get an old text back

Saving the same text twice changes nothing (the sha is the identity). Every
`run` also records the prompt it used, so no tested version is ever lost.
"""

from __future__ import annotations

import difflib
import sqlite3
from dataclasses import dataclass

from . import db
from .suite import Prompt


@dataclass
class Version:
    name: str
    version: int
    sha: str
    text: str
    note: str
    created_at: str
    is_new: bool = False


def _row(r: sqlite3.Row, is_new: bool = False) -> Version:
    return Version(r["name"], r["version"], r["sha"], r["text"], r["note"], r["created_at"], is_new)


def record(conn: sqlite3.Connection, name: str, text: str, note: str = "") -> Version:
    """Store this text as the next version of `name`, unless it is already stored."""
    sha = Prompt(name, text).sha
    old = conn.execute("SELECT * FROM prompt_versions WHERE name = ? AND sha = ?", (name, sha)).fetchone()
    if old:
        # A human note replaces an empty or automatic one; it never overwrites a human note.
        if note and not note.startswith("auto") and (not old["note"] or old["note"].startswith("auto")):
            conn.execute("UPDATE prompt_versions SET note = ? WHERE id = ?", (note, old["id"]))
            conn.commit()
            old = conn.execute("SELECT * FROM prompt_versions WHERE id = ?", (old["id"],)).fetchone()
        return _row(old)
    nxt = conn.execute("SELECT COALESCE(MAX(version), 0) + 1 FROM prompt_versions WHERE name = ?",
                       (name,)).fetchone()[0]
    conn.execute("INSERT INTO prompt_versions (name, version, sha, text, note, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                 (name, nxt, sha, text, note, db.now()))
    conn.commit()
    return _row(conn.execute("SELECT * FROM prompt_versions WHERE name = ? AND sha = ?", (name, sha)).fetchone(),
                is_new=True)


def list_versions(conn: sqlite3.Connection, name: str) -> list[Version]:
    rows = conn.execute("SELECT * FROM prompt_versions WHERE name = ? ORDER BY version", (name,)).fetchall()
    return [_row(r) for r in rows]


def get(conn: sqlite3.Connection, name: str, ref: str) -> Version:
    """ref is 'v3', '3', 'latest', or a sha prefix."""
    ref = ref.strip()
    if ref == "latest":
        r = conn.execute("SELECT * FROM prompt_versions WHERE name = ? ORDER BY version DESC LIMIT 1", (name,)).fetchone()
    elif ref.lower().lstrip("v").isdigit():
        r = conn.execute("SELECT * FROM prompt_versions WHERE name = ? AND version = ?",
                         (name, int(ref.lower().lstrip("v")))).fetchone()
    else:
        rows = conn.execute("SELECT * FROM prompt_versions WHERE name = ? AND sha LIKE ?", (name, ref + "%")).fetchall()
        if len(rows) > 1:
            raise KeyError(f"sha prefix {ref!r} matches {len(rows)} versions; give more characters")
        r = rows[0] if rows else None
    if r is None:
        raise KeyError(f"no version {ref!r} of prompt {name!r}")
    return _row(r)


def diff(conn: sqlite3.Connection, name: str, ref_a: str, ref_b: str) -> str:
    a, b = get(conn, name, ref_a), get(conn, name, ref_b)
    lines = difflib.unified_diff(a.text.splitlines(), b.text.splitlines(),
                                 f"{name} v{a.version} ({a.sha})", f"{name} v{b.version} ({b.sha})", lineterm="")
    return "\n".join(lines) or "(identical)"
