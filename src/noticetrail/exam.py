"""Score whole answers on the question sets. Every result is written as it comes, so an exam
can stop and go on later."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import time
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .ask import (
    CHECK_SYSTEM,
    FACTS_SYSTEM,
    POLICY_SYSTEM,
    Answer,
    Desk,
    from_facts,
    from_policy,
    policy_schema,
)
from .facts import Facts, Table
from .llm import Model
from .recall import Question
from .search import as_of
from .stats import wilson


@dataclass(frozen=True)
class Counting:
    id: str
    split: str
    question: str
    sql: str
    author: str


def read_counting(path: Path) -> list[Counting]:
    with path.open(newline="", encoding="utf-8") as f:
        return [Counting(**row) for row in csv.DictReader(f)]


def grade_policy(q: Question, a: Answer) -> str:
    """'right' or 'wrong' for an answer; for a refusal, whether the policy had the answer."""
    if q.quote:
        if a.refused:
            return "refused in error"
        return "right" if re.search(q.expect, a.text, re.I) else "wrong"
    return "rightly refused" if a.refused else "made up"


def same_rows(a: Table, b: Table) -> bool:
    """The same rows in any order. Averages and shares are compared to one decimal place."""

    def rows(t: Table) -> Counter[tuple[Any, ...]]:
        return Counter(
            tuple(round(float(v), 1) if isinstance(v, int | float) else v for v in row)
            for row in t.rows
        )

    return rows(a) == rows(b)


def grade_facts(q: Counting, a: Answer, facts: Facts) -> str:
    if a.table is None:
        return "refused in error"
    return "right" if same_rows(a.table, facts.ask(q.sql)) else "wrong"


def sit(
    out: Path,
    questions: Iterable[Any],
    answer: Callable[[Any], tuple[Answer, str]],
    setup: str,
    progress: Callable[[int, str, str], None] | None = None,
) -> list[dict[str, Any]]:
    """Answer each question that `out` does not hold yet for this setup."""
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = out.read_text(encoding="utf-8").splitlines() if out.exists() else []
    done = {r["id"]: r for r in map(json.loads, lines) if r["setup"] == setup}
    got = []
    for i, q in enumerate(questions, 1):
        if q.id not in done:
            start = time.perf_counter()
            a, grade = answer(q)
            done[q.id] = {
                "id": q.id,
                "setup": setup,
                "grade": grade,
                "seconds": round(time.perf_counter() - start, 1),
                "calls": a.calls,
                "answer": a.text,
                "refused": a.refused,
                "quote": a.quotes[0].text if a.quotes else "",
                "sql": a.sql,
                "draft": a.draft,
            }
            with out.open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(done[q.id], ensure_ascii=False) + "\n")
        got.append(done[q.id])
        if progress:
            progress(i, q.id, done[q.id]["grade"])
    return got


def setup_of(model: Model, *settings: Any) -> str:
    """Changes with anything that can change an answer: prompts, schemas, model, settings."""
    prompts = (POLICY_SYSTEM, policy_schema("Is it?"), CHECK_SYSTEM, FACTS_SYSTEM)
    parts = (prompts, model.identity(), settings)
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:12]


def policy_answerer(desk: Desk) -> Callable[[Question], tuple[Answer, str]]:
    names = {a.app_id: a.name for a in desk.apps}

    def answer(q: Question) -> tuple[Answer, str]:
        copy = as_of(desk.seen[q.app_id], q.as_of)
        assert copy is not None, q.id
        found = desk.find(q.question, copy)
        if not found:
            a = Answer("policy", refused="The policy does not say.")
        else:
            a = from_policy(q.question, names[q.app_id], found, desk.model, desk.second_look)
        return a, grade_policy(q, a)

    return answer


def facts_answerer(facts: Facts, model: Model) -> Callable[[Counting], tuple[Answer, str]]:
    def answer(q: Counting) -> tuple[Answer, str]:
        a = from_facts(q.question, facts, model)
        return a, grade_facts(q, a, facts)

    return answer


def summary(rows: list[dict[str, Any]]) -> str:
    n = Counter(r["grade"] for r in rows)
    has = n["right"] + n["wrong"] + n["refused in error"]
    lacks = n["rightly refused"] + n["made up"]

    def share(k: int, of: int) -> str:
        e = wilson(k, of)
        return f"{k}/{of} ({e.value:.0%}, 95% interval {e.low:.0%} to {e.high:.0%})"

    lines = []
    if has:
        lines += [
            f"answered rightly          {share(n['right'], has)}",
            f"answered wrongly          {share(n['wrong'], has)}",
            f"refused, though it is there {share(n['refused in error'], has)}",
        ]
    if lacks:
        lines += [
            f"rightly refused           {share(n['rightly refused'], lacks)}",
            f"made something up         {share(n['made up'], lacks)}",
        ]
    seconds = sorted(r["seconds"] for r in rows)
    lines.append(f"seconds for one answer    {seconds[len(seconds) // 2]} (middle value)")
    return "\n".join(lines)
