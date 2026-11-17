"""Database steps that sit between modules: parse stored pages into versions and sections."""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass

from .parse import (
    PARSER_VERSION,
    SHORT_TEXT,
    latin_share,
    normalise,
    raw_to_text,
    sectionise,
    version_hash,
)
from .store import BlobStore

__all__ = ["SHORT_TEXT", "app_status", "looks_like_policy", "parse_pending", "snapshot"]


_POLICY_WORDS = re.compile(r"\bpersonal (data|information)\b|\bprivacy\b", re.I)


def looks_like_policy(text: str) -> bool:
    """Crude guard against soft 404s (a homepage served at the policy URL): a policy says
    "privacy" or "personal data/information" many times. Used for flagging, not filtering."""
    return len(text) >= SHORT_TEXT and len(_POLICY_WORDS.findall(text)) >= 5


def app_status(conn: sqlite3.Connection, app_ids: list[str], kind: str) -> dict[str, str]:
    """Each app's state after its latest fetch of this kind ('live' or 'wayback'):
    'policy', 'short_text', 'not_policy', 'unparsed', 'never_fetched', or the fetch outcome."""
    return {a: s for a, (s, _) in _resolve(conn, app_ids, kind).items()}


def snapshot(conn: sqlite3.Connection, app_ids: list[str], kind: str) -> dict[str, str]:
    """app_id -> version hash, for the apps whose latest fetch of this kind is a policy."""
    return {a: v for a, (s, v) in _resolve(conn, app_ids, kind).items() if s == "policy" and v}


def _resolve(
    conn: sqlite3.Connection, app_ids: list[str], kind: str
) -> dict[str, tuple[str, str | None]]:
    status: dict[str, tuple[str, str | None]] = {}
    for app_id in app_ids:
        # Within the app's latest run, an ok fetch with the most text wins (a browser
        # re-fetch over a JavaScript shell); otherwise the last attempt says what failed.
        row = conn.execute(
            """SELECT f.outcome, f.sha256 FROM fetch f
               JOIN run r ON r.id = f.run_id
               LEFT JOIN page p ON p.sha256 = f.sha256 AND p.parser_version = ?
               WHERE f.app_id = ? AND r.kind = ?
                 AND f.run_id = (SELECT MAX(f2.run_id) FROM fetch f2 JOIN run r2
                                 ON r2.id = f2.run_id WHERE f2.app_id = ? AND r2.kind = ?)
               ORDER BY f.outcome = 'ok' DESC, COALESCE(p.n_chars, -1) DESC, f.id DESC
               LIMIT 1""",
            (PARSER_VERSION, app_id, kind, app_id, kind),
        ).fetchone()
        if row is None:
            status[app_id] = ("never_fetched", None)
            continue
        if row["outcome"] != "ok":
            status[app_id] = (row["outcome"], None)
            continue
        page = conn.execute(
            """SELECT p.n_chars, p.version_hash, v.text FROM page p
               LEFT JOIN version v USING (version_hash)
               WHERE p.sha256 = ? AND p.parser_version = ?""",
            (row["sha256"], PARSER_VERSION),
        ).fetchone()
        if page is None:
            status[app_id] = ("unparsed", None)
        elif page["n_chars"] < SHORT_TEXT:
            status[app_id] = ("short_text", page["version_hash"])
        else:
            ok = looks_like_policy(page["text"])
            status[app_id] = ("policy" if ok else "not_policy", page["version_hash"])
    return status


@dataclass
class ParseStats:
    parsed: int = 0
    skipped: int = 0
    short: int = 0
    failed: int = 0


def parse_pending(conn: sqlite3.Connection, store: BlobStore) -> ParseStats:
    """Parse every stored page that has no row for the current parser version. Idempotent."""
    stats = ParseStats()
    pending = conn.execute(
        """SELECT f.sha256, MAX(f.content_type) AS content_type FROM fetch f
           WHERE f.outcome = 'ok' AND f.sha256 IS NOT NULL
             AND NOT EXISTS (SELECT 1 FROM page p
                             WHERE p.sha256 = f.sha256 AND p.parser_version = ?)
           GROUP BY f.sha256""",
        (PARSER_VERSION,),
    ).fetchall()
    for row in pending:
        sha = row["sha256"]
        try:
            text = normalise(raw_to_text(store.get(sha), row["content_type"]))
        except OSError as e:
            with conn:
                conn.execute(
                    "INSERT INTO page (sha256, parser_version, n_chars, error) VALUES (?, ?, 0, ?)",
                    (sha, PARSER_VERSION, f"{type(e).__name__}: {e}"[:300]),
                )
            stats.failed += 1
            continue
        vhash = version_hash(text) if text else None
        with conn:
            if vhash is not None:
                exists = conn.execute(
                    "SELECT 1 FROM version WHERE version_hash = ?", (vhash,)
                ).fetchone()
                if not exists:
                    conn.execute(
                        "INSERT INTO version (version_hash, text, n_chars) VALUES (?, ?, ?)",
                        (vhash, text, len(text)),
                    )
                    conn.executemany(
                        """INSERT INTO section (version_hash, ord, section_hash, heading, text)
                           VALUES (?, ?, ?, ?, ?)""",
                        [
                            (vhash, i, s.sha256, s.heading, s.text)
                            for i, s in enumerate(sectionise(text))
                        ],
                    )
            conn.execute(
                """INSERT INTO page (sha256, parser_version, version_hash, n_chars, latin_share)
                   VALUES (?, ?, ?, ?, ?)""",
                (sha, PARSER_VERSION, vhash, len(text), latin_share(text)),
            )
        stats.parsed += 1
        stats.short += len(text) < SHORT_TEXT
    stats.skipped = (
        conn.execute(
            "SELECT COUNT(*) FROM page WHERE parser_version = ?", (PARSER_VERSION,)
        ).fetchone()[0]
        - stats.parsed
    )
    return stats
