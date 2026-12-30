"""Does search find the section that holds the answer? Scored on questions with a known quote."""

from __future__ import annotations

import csv
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass, fields
from pathlib import Path

from .extract import evidence_ok
from .search import Embedder, Index, Passage, Seen, as_of, passages, section_vectors


@dataclass(frozen=True)
class Question:
    id: str
    split: str
    app_id: str
    as_of: str
    question: str
    quote: str  # words of the policy that hold the answer; empty if it has none
    expect: str  # pattern a right answer matches
    absent: str  # pattern that matches nowhere in a policy without the answer
    author: str


def read_questions(path: Path) -> list[Question]:
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != tuple(x.name for x in fields(Question)):
            raise ValueError(f"{path}: unexpected columns")
        return [Question(**row) for row in reader]


@dataclass(frozen=True)
class Recall:
    method: str
    scope: str
    n: int
    hits: dict[int, int]  # k -> questions whose section is among the first k

    def at(self, k: int) -> float:
        return self.hits[k] / self.n


def rank_of(found: list[Passage], order: list[int], q: Question) -> int | None:
    """Place of the first section of the right app that holds the quote, from 1."""
    for place, i in enumerate(order, 1):
        if found[i].app_id == q.app_id and evidence_ok(q.quote, found[i].text):
            return place
    return None


def measure(
    conn: sqlite3.Connection,
    seen: dict[str, list[Seen]],
    questions: list[Question],
    embed: Embedder | None,
    ks: tuple[int, ...] = (1, 3, 5, 8),
) -> list[Recall]:
    """Each way of ranking, over the app's own policy and over every app's policy of that day.
    The first row is what picking sections at random would score."""
    asked = [q for q in questions if q.quote]
    ranks: dict[tuple[str, str], list[int | None]] = {}
    chance = dict.fromkeys(ks, 0.0)
    methods: dict[str, Callable[[Index, str], list[int]]] = {"keyword": Index.keyword}
    if embed is not None:
        methods |= {
            "vector": lambda i, q: i.vector(q, embed),
            "both": lambda i, q: i.both(q, embed),
        }

    def index(copies: list[Seen]) -> Index:
        found = passages(conn, copies)
        return Index(found, section_vectors(conn, found, embed) if embed else None)

    for day in sorted({q.as_of for q in asked}):
        now = {a: c for a, v in seen.items() if (c := as_of(v, day))}
        everyone = index(list(now.values()))
        for q in (q for q in asked if q.as_of == day):
            own = index([now[q.app_id]])
            n = len(own.found)
            good = sum(evidence_ok(q.quote, p.text) for p in own.found)
            for k in ks:
                miss = 1.0
                for i in range(min(k, n)):
                    miss *= max(n - good - i, 0) / (n - i)
                chance[k] += 1 - miss
            for scope, idx in (("one app", own), ("all apps", everyone)):
                for name, rank in methods.items():
                    ranks.setdefault((name, scope), []).append(
                        rank_of(idx.found, rank(idx, q.question), q)
                    )
    out = [Recall("chance", "one app", len(asked), {k: round(v) for k, v in chance.items()})]
    for (name, scope), got in ranks.items():
        hits = {k: sum(r is not None and r <= k for r in got) for k in ks}
        out.append(Recall(name, scope, len(asked), hits))
    return out
