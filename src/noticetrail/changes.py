"""What changed between two versions of a policy, at the section level."""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field

from .parse import Section, is_volatile

# Below this similarity two sections are treated as one removed and one added.
MATCH_RATIO = 0.6


@dataclass
class SectionDiff:
    unchanged: int = 0
    moved: list[str] = field(default_factory=list)  # headings of unchanged-but-reordered
    modified: list[tuple[Section, Section, float]] = field(default_factory=list)
    added: list[Section] = field(default_factory=list)
    removed: list[Section] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return bool(self.modified or self.added or self.removed)


def _ratio(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def section_diff(old: list[Section], new: list[Section]) -> SectionDiff:
    """Match identical sections by hash first (order ignored, so a reordering is a move,
    not a removal and an addition), then pair the rest by heading and text similarity."""
    d = SectionDiff()
    old_left = list(enumerate(old))
    new_left = list(enumerate(new))
    for j, s in list(new_left):
        hit = next(((i, o) for i, o in old_left if o.sha256 == s.sha256), None)
        if hit is not None:
            old_left.remove(hit)
            new_left.remove((j, s))
            d.unchanged += 1
            if hit[0] != j:
                d.moved.append(s.heading)
    # Greedy pairing, best-scoring pairs first; a same heading counts as a strong hint.
    candidates = sorted(
        (
            (_ratio(o.text, s.text) + (0.2 if o.heading and o.heading == s.heading else 0), i, j)
            for i, o in old_left
            for j, s in new_left
        ),
        reverse=True,
    )
    used_old: set[int] = set()
    used_new: set[int] = set()
    old_by_i, new_by_j = dict(old_left), dict(new_left)
    for score, i, j in candidates:
        if i in used_old or j in used_new or score < MATCH_RATIO:
            continue
        used_old.add(i)
        used_new.add(j)
        d.modified.append((old_by_i[i], new_by_j[j], min(score, 1.0)))
    d.added = [s for j, s in new_left if j not in used_new]
    d.removed = [o for i, o in old_left if i not in used_old]
    # A moved section's original position is not meaningful once others changed; report
    # moves only when nothing else did, so they never mask a real edit.
    if d.changed:
        d.moved = []
    return d


def changed_lines(old: str, new: str) -> list[str]:
    """Line-level diff of two section texts, '+' and '-' lines only."""
    return [
        line
        for line in difflib.unified_diff(old.split("\n"), new.split("\n"), n=0, lineterm="")
        if line[:1] in "+-" and line[:3] not in ("+++", "---")
    ]


# Policy pages carry page chrome that changes every week (stock tickers, playlists, banners,
# menus): 12 of 14 weekly version changes on 16 Nov 2026. A changed line counts as a policy
# change only if it holds an email address, or is a sentence (not a menu or button) that
# talks about data practices. Judging a line by its section instead caught more real edits
# but flagged chrome, which sits at the end of the last policy section. Known misses: lines
# with no data word, such as Airtel's "Promote and market products..." purpose bullet, and
# short lines such as "Name: Mr X" or "- Aadhaar number" added to a list.
_POLICY_TERM = re.compile(
    r"\b(personal (data|information|details)|data|information|privacy|consent|collect"
    r"|shar(e|es|ed|ing)\b|disclos"
    r"|retain|retention|delet|eras|grievance|complain|rights\b|right to|nominat|child|minor"
    r"|cookie|third[- ]part|transfer|withdraw|opt[- ]?(out|in)\b|processing|processed|security"
    r"|protection|officer)",
    re.I,
)
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")


def _content_lines(text: str) -> list[str]:
    out = []
    for line in text.split("\n"):
        line = line.lstrip("#- ").strip()
        if sum(c.isalpha() for c in line) < 3 or is_volatile(line):
            continue
        # "A | B | C | D" outside a table is a link bar; table rows start with "|".
        if not line.startswith("|") and line.count(" | ") >= 3:
            continue
        out.append(line)
    return out


def _is_sentence(line: str) -> bool:
    # Menus and buttons are short or Mostly Capitalised Words; policy prose is neither.
    words = [w for w in line.split() if w[:1].isalpha()]
    return len(words) >= 6 and sum(w[0].islower() for w in words) >= len(words) / 2


def policy_lines(old: str, new: str) -> list[str]:
    """Changed lines ('+'/'-') of two normalised policy texts that state something about
    data practices. Heading levels, bullets, punctuation-only lines, volatile dates, link
    bars and menus are ignored."""
    return [
        line
        for line in changed_lines("\n".join(_content_lines(old)), "\n".join(_content_lines(new)))
        if _EMAIL.search(line) or (_POLICY_TERM.search(line) and _is_sentence(line[1:]))
    ]
