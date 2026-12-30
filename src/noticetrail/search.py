"""Find the policy that stood on a given day, and the sections of it that fit a question."""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import httpx
import numpy as np
from numpy.typing import NDArray

from .parse import PARSER_VERSION
from .pipeline import looks_like_policy

Vectors = NDArray[np.float32]
Embedder = Callable[[Sequence[str]], Vectors]

EMBED_MODEL = "nomic-embed-text"
RRF = 60  # the usual constant of reciprocal rank fusion (Cormack et al., 2009)


@dataclass(frozen=True)
class Seen:
    app_id: str
    day: str  # when this text was on the app's site: the fetch, or the Archive's capture
    version_hash: str


@dataclass(frozen=True)
class Passage:
    app_id: str
    section_hash: str
    heading: str
    text: str


def history(conn: sqlite3.Connection) -> dict[str, list[Seen]]:
    """Every copy of every policy, oldest first. Pages that are not a policy are left out."""
    rows = conn.execute(
        """SELECT f.app_id, f.run_id, p.version_hash, p.n_chars, v.text,
                  CASE WHEN f.capture_ts IS NULL THEN substr(f.fetched_at, 1, 10)
                       ELSE substr(f.capture_ts, 1, 4) || '-' || substr(f.capture_ts, 5, 2)
                            || '-' || substr(f.capture_ts, 7, 2) END AS day
           FROM fetch f
           JOIN page p ON p.sha256 = f.sha256 AND p.parser_version = ?
           JOIN version v USING (version_hash)
           WHERE f.outcome = 'ok' ORDER BY p.n_chars, f.id""",
        (PARSER_VERSION,),
    ).fetchall()
    # The longest text of a run wins: a browser's copy over an empty JavaScript page.
    best = {(r["app_id"], r["run_id"]): r for r in rows if looks_like_policy(r["text"])}
    out: dict[str, list[Seen]] = {}
    for r in sorted(best.values(), key=lambda r: (r["app_id"], r["day"], r["run_id"])):
        out.setdefault(r["app_id"], []).append(Seen(r["app_id"], r["day"], r["version_hash"]))
    return out


def as_of(copies: list[Seen], day: str) -> Seen | None:
    """The last copy seen on or before this day."""
    past = [c for c in copies if c.day <= day]
    return past[-1] if past else None


def passages(conn: sqlite3.Connection, copies: Sequence[Seen]) -> list[Passage]:
    out = []
    for c in copies:
        for r in conn.execute(
            "SELECT section_hash, heading, text FROM section WHERE version_hash = ? ORDER BY ord",
            (c.version_hash,),
        ):
            out.append(Passage(c.app_id, r["section_hash"], r["heading"], r["text"]))
    return out


def ollama_embedder(
    base_url: str = "http://127.0.0.1:11434", gpu: bool = True, timeout: float = 600
) -> Embedder:
    client = httpx.Client(base_url=base_url, timeout=timeout)

    def embed(texts: Sequence[str]) -> Vectors:
        # A section in an Indian script can pass the model's 2,048 tokens; its beginning then
        # stands for it. Keyword search still reads all of it.
        body = {"model": EMBED_MODEL, "input": list(texts), "truncate": True}
        r = client.post("/api/embed", json=body if gpu else {**body, "options": {"num_gpu": 0}})
        r.raise_for_status()
        return np.asarray(r.json()["embeddings"], dtype=np.float32)

    return embed


def section_vectors(
    conn: sqlite3.Connection,
    found: Sequence[Passage],
    embed: Embedder,
    batch: int = 16,
    progress: Callable[[int, int], None] | None = None,
) -> Vectors:
    """One unit vector per passage. Each distinct section is embedded once and kept."""
    # The model was trained with these prefixes; without them its rankings are worse.
    texts = {p.section_hash: f"search_document: {p.heading}\n{p.text}" for p in found}
    have = {
        r[0]
        for r in conn.execute("SELECT section_hash FROM embedding WHERE model = ?", (EMBED_MODEL,))
    }
    todo = [h for h in texts if h not in have]
    for i in range(0, len(todo), batch):
        part = todo[i : i + batch]
        got = embed([texts[h] for h in part])
        with conn:
            conn.executemany(
                "INSERT INTO embedding VALUES (?, ?, ?)",
                [(h, EMBED_MODEL, _unit(v).tobytes()) for h, v in zip(part, got, strict=True)],
            )
        if progress:
            progress(min(i + batch, len(todo)), len(todo))
    kept = {
        r[0]: np.frombuffer(r[1], dtype=np.float32)
        for r in conn.execute(
            "SELECT section_hash, vector FROM embedding WHERE model = ?", (EMBED_MODEL,)
        )
        if r[0] in texts
    }
    return np.stack([kept[p.section_hash] for p in found])


def _unit(v: Vectors) -> Vectors:
    return np.asarray(v / np.linalg.norm(v), dtype=np.float32)


_STOP = frozenset(
    ("a", "an", "and", "are", "as", "at", "be", "by", "can", "could", "did", "do", "does", "for",
     "from", "has", "have", "how", "i", "if", "in", "is", "it", "its", "me", "my", "of", "on",
     "or", "say", "says", "so", "that", "the", "their", "them", "they", "this", "to", "was",
     "what", "when", "where", "which", "who", "will", "with", "would", "you", "your")
)  # fmt: skip


class Index:
    """Keyword and vector ranking over a fixed list of passages."""

    def __init__(self, found: Sequence[Passage], vectors: Vectors | None = None) -> None:
        self.found = list(found)
        self.vectors = vectors
        self._db = sqlite3.connect(":memory:")
        self._db.execute("CREATE VIRTUAL TABLE t USING fts5(body, tokenize='porter unicode61')")
        self._db.executemany(
            "INSERT INTO t (rowid, body) VALUES (?, ?)",
            [(i, f"{p.heading}\n{p.text}") for i, p in enumerate(self.found)],
        )

    def keyword(self, question: str) -> list[int]:
        words = [w for w in re.findall(r"\w+", question.lower()) if w not in _STOP]
        if not words:
            return []
        # Quoted, so that nothing a user types is read as FTS5 syntax.
        match = " OR ".join(f'"{w}"' for w in dict.fromkeys(words))
        rows = self._db.execute(
            "SELECT rowid FROM t WHERE t MATCH ? ORDER BY rank, rowid", (match,)
        )
        return [r[0] for r in rows]

    def vector(self, question: str, embed: Embedder) -> list[int]:
        assert self.vectors is not None
        q = _unit(embed([f"search_query: {question}"])[0])
        return [int(i) for i in np.argsort(-(self.vectors @ q), kind="stable")]

    def both(self, question: str, embed: Embedder) -> list[int]:
        return fuse([self.keyword(question), self.vector(question, embed)])


def fuse(rankings: Sequence[Sequence[int]]) -> list[int]:
    """Reciprocal rank fusion."""
    score: dict[int, float] = {}
    for ranking in rankings:
        for place, i in enumerate(ranking, 1):
            score[i] = score.get(i, 0.0) + 1 / (RRF + place)
    return sorted(score, key=lambda i: (-score[i], i))
