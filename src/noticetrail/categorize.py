"""Group A: label a policy section with OPP-115's ten data-practice categories.

This is the benchmark half of the extractor: its accuracy on expert labels (OPP-115) is
the public, comparable number. Results are cached by (text hash, fingerprint)."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from .llm import Model
from .opp115 import CATEGORIES

# After Wilson et al. (2016), Table 1, spelled out. The first, shorter prompt marked
# first-party collection on almost every passage; this one was chosen on the dev split
# (see docs/decisions.md). Any edit here changes the fingerprint and so the cache.
DEFINITIONS = {
    "First Party Collection/Use": "the company that runs the service itself collects, "
    "receives or uses information about users: what it collects, how, or for what purpose",
    "Third Party Sharing/Collection": "user information is shared with, sold to or disclosed "
    "to another party (service providers, advertisers, affiliates, authorities, a buyer of "
    "the business), or another party collects information through the service (ad "
    "networks, analytics, social plug-ins)",
    "User Choice/Control": "an option the user has about their information: opting in or "
    "out, unsubscribing, cookie or browser settings, declining to give information, consent",
    "User Access, Edit and Deletion": "the user can view, correct, update or delete their "
    "information or account",
    "Data Retention": "how long information is kept, or that it is kept or stored after some event",
    "Data Security": "how information is protected (encryption, access limits, passwords), "
    "including statements that security cannot be guaranteed",
    "Policy Change": "whether and how users are told when the policy changes",
    "Do Not Track": "how the service responds to browser Do Not Track signals; only when "
    "the passage names Do Not Track",
    "International and Specific Audiences": "practices for a specific group: children, "
    "California residents, Europeans, users outside the country, or transfer of data "
    "between countries",
    "Other": "introductions, titles and headings, general statements about the policy "
    "itself, how to contact the company, links to other sites, and practices not covered "
    "above",
}
KEYS = {c: f"c{i}" for i, c in enumerate(CATEGORIES)}  # JSON-safe property names

_RULES = (
    "Rules:\n"
    "- Mark a category true only when the passage states something about it. A passing "
    "mention of user information is not enough.\n"
    f"- A title or heading with no statement of practice is {KEYS['Other']} only.\n"
    f"- {KEYS['First Party Collection/Use']} needs the company itself collecting or using "
    f"information. Sharing with others is {KEYS['Third Party Sharing/Collection']}, not "
    f"{KEYS['First Party Collection/Use']}, unless the passage also describes the company's "
    "own collection or use.\n"
    f"- {KEYS['Other']} can be true together with other categories when the passage also has "
    "introductory or general text, or contact details."
)
SYSTEM = (
    "You label one passage of a privacy policy with every data-practice category it "
    "discusses. A passage can have several categories.\n\nCategories:\n"
    + "\n".join(f"- {KEYS[c]} ({c}): {DEFINITIONS[c]}" for c in CATEGORIES)
    + "\n\n"
    + _RULES
)
SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {KEYS[c]: {"type": "boolean"} for c in CATEGORIES},
    "required": [KEYS[c] for c in CATEGORIES],
}

DDL = """
CREATE TABLE IF NOT EXISTS category_label (
    text_hash TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    labels TEXT,
    latency_ms INTEGER,
    error TEXT,
    PRIMARY KEY (text_hash, fingerprint)
);
"""


def fingerprint(model_identity: str) -> str:
    spec = {"system": SYSTEM, "schema": SCHEMA, "model": model_identity}
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def label_all(
    conn: sqlite3.Connection,
    model: Model,
    texts: Iterable[str],
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, frozenset[str] | None]:
    """Labels for each distinct text (None where the model call failed). Cached."""
    conn.executescript(DDL)
    fp = fingerprint(model.identity())
    unique = list(dict.fromkeys(texts))
    # Failed calls (labels NULL) are retried, not cached as failures.
    done = {
        r[0]: r[1]
        for r in conn.execute(
            "SELECT text_hash, labels FROM category_label "
            "WHERE fingerprint = ? AND labels IS NOT NULL",
            (fp,),
        )
    }
    todo = [t for t in unique if text_hash(t) not in done]
    for i, text in enumerate(todo):
        labels, latency, error = None, None, None
        try:
            reply = model.chat_json(SYSTEM, f"Passage:\n{text}", SCHEMA)
            labels = json.dumps(sorted(c for c in CATEGORIES if reply.data.get(KEYS[c])))
            latency = reply.latency_ms
        except Exception as e:  # noqa: BLE001 - recorded, the run goes on
            error = f"{type(e).__name__}: {e}"[:300]
        with conn:
            conn.execute(
                "INSERT OR REPLACE INTO category_label VALUES (?, ?, ?, ?, ?)",
                (text_hash(text), fp, labels, latency, error),
            )
        done[text_hash(text)] = labels
        if progress:
            progress(i + 1, len(todo))
    return {
        t: (frozenset(json.loads(done[text_hash(t)])) if done[text_hash(t)] else None)
        for t in unique
    }


@dataclass(frozen=True)
class Score:
    category: str
    support: int
    precision: float
    recall: float
    f1: float


def score(gold: list[frozenset[str]], pred: list[frozenset[str]]) -> list[Score]:
    """Per-category precision, recall and F1 over segments (multi-label)."""
    out = []
    for c in CATEGORIES:
        tp = sum(c in g and c in p for g, p in zip(gold, pred, strict=True))
        fp = sum(c not in g and c in p for g, p in zip(gold, pred, strict=True))
        fn = sum(c in g and c not in p for g, p in zip(gold, pred, strict=True))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out.append(Score(c, tp + fn, prec, rec, f1))
    return out
