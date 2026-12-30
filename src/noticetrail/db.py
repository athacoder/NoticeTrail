"""SQLite schema, versioned with PRAGMA user_version."""

from __future__ import annotations

import sqlite3
from pathlib import Path

# Append only. Each entry moves the schema from version i to i + 1.
MIGRATIONS = [
    """
    CREATE TABLE run (
        id INTEGER PRIMARY KEY,
        kind TEXT NOT NULL CHECK (kind IN ('live', 'wayback')),
        started_at TEXT NOT NULL,
        finished_at TEXT,
        target_date TEXT
    );
    CREATE TABLE fetch (
        id INTEGER PRIMARY KEY,
        run_id INTEGER NOT NULL REFERENCES run(id),
        app_id TEXT NOT NULL,
        requested_url TEXT NOT NULL,
        fetched_at TEXT NOT NULL,
        outcome TEXT NOT NULL,
        method TEXT NOT NULL,
        http_status INTEGER,
        final_url TEXT,
        content_type TEXT,
        sha256 TEXT,
        n_bytes INTEGER,
        capture_ts TEXT,
        error TEXT
    );
    CREATE INDEX fetch_app ON fetch(app_id, fetched_at);
    CREATE INDEX fetch_sha ON fetch(sha256);
    """,
    """
    CREATE TABLE page (
        sha256 TEXT NOT NULL,
        parser_version INTEGER NOT NULL,
        version_hash TEXT,
        n_chars INTEGER NOT NULL,
        latin_share REAL,
        error TEXT,
        PRIMARY KEY (sha256, parser_version)
    );
    CREATE TABLE version (
        version_hash TEXT PRIMARY KEY,
        text TEXT NOT NULL,
        n_chars INTEGER NOT NULL
    );
    CREATE TABLE section (
        version_hash TEXT NOT NULL REFERENCES version(version_hash),
        ord INTEGER NOT NULL,
        section_hash TEXT NOT NULL,
        heading TEXT NOT NULL,
        text TEXT NOT NULL,
        PRIMARY KEY (version_hash, ord)
    );
    CREATE INDEX section_hash ON section(section_hash);
    """,
    """
    CREATE TABLE extraction (
        section_hash TEXT NOT NULL,
        fingerprint TEXT NOT NULL,
        asked TEXT NOT NULL,
        output TEXT,
        model TEXT NOT NULL,
        latency_ms INTEGER,
        created_at TEXT NOT NULL,
        error TEXT,
        PRIMARY KEY (section_hash, fingerprint)
    );
    CREATE TABLE field_value (
        section_hash TEXT NOT NULL,
        fingerprint TEXT NOT NULL,
        field TEXT NOT NULL,
        present INTEGER NOT NULL,
        detail TEXT,
        evidence TEXT NOT NULL,
        evidence_ok INTEGER NOT NULL,
        PRIMARY KEY (section_hash, fingerprint, field)
    );
    """,
    """
    CREATE TABLE embedding (
        section_hash TEXT NOT NULL,
        model TEXT NOT NULL,
        vector BLOB NOT NULL,
        PRIMARY KEY (section_hash, model)
    );
    """,
]


def connect(path: Path | str) -> sqlite3.Connection:
    if isinstance(path, Path):
        path.parent.mkdir(parents=True, exist_ok=True)
    # A collection and an extraction may run at once; each write is short, so waiting for
    # the other's lock beats failing.
    conn = sqlite3.connect(path, timeout=60)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    migrate(conn)
    return conn


def migrate(conn: sqlite3.Connection) -> None:
    current = conn.execute("PRAGMA user_version").fetchone()[0]
    for i in range(current, len(MIGRATIONS)):
        with conn:
            conn.executescript(f"BEGIN; {MIGRATIONS[i]} PRAGMA user_version = {i + 1}; COMMIT;")
