"""Counting questions: three small tables of facts, and a guard for SQL that a model wrote.

The tables live in memory in a database of their own, so there is no other table to read and
nothing to damage. SQLite itself then refuses everything but plain reads of those; the
guard never looks at the SQL text, because text can be disguised."""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from typing import Any

from .extract import DONE_SQL, FIELD_NAMES, policy_fields
from .registry import App
from .search import Seen

# Fields whose detail is worth asking about, and the column that holds it.
DETAILS = {
    "contact_person": "contact_text",
    "grievance_officer": "grievance_officer_text",
    "retention_stated": "retention_text",
    "withdraw_consent": "withdraw_text",
    "last_updated": "last_updated_text",
}
FLAGS = tuple(f for f in FIELD_NAMES if f != "grievance_days")
# Now and before are separate tables, and each repeats the app's name and sector. With one
# table and a date column, models forgot the column and counted apps twice; without the
# sector, they asked for it anyway and were refused.
TABLES = {"now": "policies", "before": "policies_before"}
_APP = "app_id TEXT PRIMARY KEY, name TEXT NOT NULL, company TEXT NOT NULL, sector TEXT NOT NULL"
_COLUMNS = f"""
  {_APP}, seen_on TEXT NOT NULL,
  {", ".join(f"{f} INTEGER" for f in FLAGS)}, grievance_days INTEGER,
  {", ".join(f"{c} TEXT" for c in DETAILS.values())}"""
SCHEMA = f"""
CREATE TABLE apps (
  {_APP});
CREATE TABLE policies ({_COLUMNS});
CREATE TABLE policies_before ({_COLUMNS});
"""

FUNCTIONS = frozenset(
    ("count", "sum", "total", "avg", "min", "max", "round", "abs", "coalesce", "ifnull", "nullif",
     "iif", "lower", "upper", "length", "substr", "substring", "trim", "ltrim", "rtrim", "instr",
     "replace", "like", "glob", "group_concat", "string_agg")
)  # fmt: skip
MAX_ROWS = 200
STEP, MAX_STEPS = 10_000, 500  # five million virtual machine steps, well under a second
_LIMITS = {
    sqlite3.SQLITE_LIMIT_SQL_LENGTH: 4_000,
    sqlite3.SQLITE_LIMIT_LENGTH: 1_000_000,
    sqlite3.SQLITE_LIMIT_EXPR_DEPTH: 100,
    sqlite3.SQLITE_LIMIT_COMPOUND_SELECT: 10,
    sqlite3.SQLITE_LIMIT_FUNCTION_ARG: 10,
    sqlite3.SQLITE_LIMIT_LIKE_PATTERN_LENGTH: 200,
    sqlite3.SQLITE_LIMIT_ATTACHED: 0,
    sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER: 0,
}


# The DPDP Rules were notified on this day; it divides the two snapshots.
RULES = "2025-11-13"


class Refused(ValueError):
    """The database would not run this SQL."""


@dataclass(frozen=True)
class Copy:
    """One app's policy as it was seen on one day."""

    app_id: str
    snapshot: str
    seen_on: str
    version_hash: str


@dataclass(frozen=True)
class Table:
    columns: tuple[str, ...]
    rows: tuple[tuple[Any, ...], ...]
    cut: bool  # more rows existed than are shown


def _allow(action: int, a: str | None, b: str | None, _db: str | None, _via: str | None) -> int:
    if action == sqlite3.SQLITE_SELECT:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_READ and a in ("apps", *TABLES.values()):
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION and (b or "").lower() in FUNCTIONS:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def fully_extracted(conn: sqlite3.Connection, version_hash: str, fp: str) -> bool:
    left = conn.execute(
        f"SELECT COUNT(*) FROM section s WHERE s.version_hash = ? AND NOT EXISTS ({DONE_SQL})",
        (version_hash, fp),
    ).fetchone()[0]
    return bool(left == 0)


def snapshots(
    conn: sqlite3.Connection, seen: dict[str, list[Seen]], day: str, fp: str
) -> list[Copy]:
    """Each app's last copy before the Rules, and its last one after them up to `day`. An app
    seen only before the Rules has no row for now. New copies wait for the extractor, so the
    newest one it has finished is taken; if it has finished none, the newest."""
    out = []
    for app_id, copies in seen.items():
        for name, some in (
            ("before", [c for c in copies if c.day <= RULES]),
            ("now", [c for c in copies if RULES < c.day <= day]),
        ):
            read = (c for c in reversed(some) if fully_extracted(conn, c.version_hash, fp))
            if some:
                c = next(read, some[-1])
                out.append(Copy(app_id, name, c.day, c.version_hash))
    return out


def load(conn: sqlite3.Connection, apps: list[App], copies: list[Copy], fp: str) -> Facts:
    """Facts of these copies. A policy with a section nobody has read yet gets NULL, because
    "not found" would be a claim about text that was never looked at."""
    rows: list[tuple[Any, ...]] = []
    for c in copies:
        if not fully_extracted(conn, c.version_hash, fp):
            rows.append((c.app_id, c.snapshot, c.seen_on, *[None] * (len(FLAGS) + 6)))
            continue
        got = policy_fields(conn, c.version_hash, fp)
        days = re.search(r"\d+", got["grievance_days"].detail or "")
        rows.append(
            (c.app_id, c.snapshot, c.seen_on, *(int(got[f].present) for f in FLAGS),
             int(days[0]) if days else None, *(got[f].detail for f in DETAILS))
        )  # fmt: skip
    return Facts([(a.app_id, a.name, a.company, a.sector) for a in apps], rows)


class Facts:
    def __init__(self, apps: list[tuple[Any, ...]], policies: list[tuple[Any, ...]]) -> None:
        self._db = sqlite3.connect(":memory:", isolation_level=None)
        self._db.executescript(SCHEMA)
        self._db.executemany(f"INSERT INTO apps VALUES ({','.join('?' * 4)})", apps)
        who = {a[0]: a for a in apps}
        width = len(FLAGS) + 6 + len(DETAILS)
        for app_id, snapshot, *rest in policies:
            self._db.execute(
                f"INSERT INTO {TABLES[snapshot]} VALUES ({','.join('?' * width)})",
                (*who[app_id], *rest),
            )
        self._steps = 0
        for limit, value in _LIMITS.items():
            self._db.setlimit(limit, value)
        self._db.set_progress_handler(self._tick, STEP)
        self._db.set_authorizer(_allow)

    def _tick(self) -> int:
        self._steps += 1
        return int(self._steps > MAX_STEPS)

    def ask(self, sql: str) -> Table:
        self._steps = 0
        try:
            cur = self._db.execute(sql)
            rows = cur.fetchmany(MAX_ROWS + 1)
            columns = tuple(d[0] for d in cur.description or ())
            cur.close()
        except (sqlite3.Error, sqlite3.Warning, UnicodeError, ValueError) as e:
            raise Refused(str(e)) from e
        if not columns:
            raise Refused("not a query")
        return Table(columns, tuple(rows[:MAX_ROWS]), len(rows) > MAX_ROWS)
