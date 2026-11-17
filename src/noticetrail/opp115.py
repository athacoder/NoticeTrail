"""OPP-115 (Wilson et al., ACL 2016): 115 website policies, segments labelled by experts.

Licence: research, teaching and scholarship only, in the spirit of CC BY-NC (manual.txt).
The corpus is read from the downloaded zip and never redistributed.
"""

from __future__ import annotations

import csv
import io
import random
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

from .parse import normalise

CATEGORIES = (
    "First Party Collection/Use",
    "Third Party Sharing/Collection",
    "User Choice/Control",
    "User Access, Edit and Deletion",
    "Data Retention",
    "Data Security",
    "Policy Change",
    "Do Not Track",
    "International and Specific Audiences",
    "Other",
)
_BR = re.compile(r"<br\s*/?>", re.I)
_TAG = re.compile(r"<[^>]+>")


@dataclass(frozen=True)
class Segment:
    policy: str
    index: int
    text: str
    labels: frozenset[str]


def _segment_text(html: str) -> str:
    import html as html_lib

    return normalise(html_lib.unescape(_TAG.sub(" ", _BR.sub("\n", html))))


def load(zip_path: Path, threshold: str = "0.75") -> dict[str, list[Segment]]:
    """Policies keyed by file stem (e.g. '105_amazon.com'). A segment carries a category
    when the consolidated annotations at `threshold` give it one; 0.75 is the middle of
    the three thresholds the corpus ships."""
    policies: dict[str, list[Segment]] = {}
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        for name in names:
            if not (name.startswith("OPP-115/sanitized_policies/") and name.endswith(".html")):
                continue
            stem = Path(name).stem
            raw = z.read(name).decode("utf-8", errors="replace").split("|||")
            labels: list[set[str]] = [set() for _ in raw]
            cons = f"OPP-115/consolidation/threshold-{threshold}-overlap-similarity/{stem}.csv"
            for row in csv.reader(io.StringIO(z.read(cons).decode("utf-8"))):
                seg, category = int(row[4]), row[5]
                if category not in CATEGORIES:
                    raise ValueError(f"{stem}: unknown category {category!r}")
                labels[seg].add(category)
            policies[stem] = [
                Segment(stem, i, _segment_text(h), frozenset(lab))
                for i, (h, lab) in enumerate(zip(raw, labels, strict=True))
            ]
    return policies


def split(policy_ids: list[str], n_dev: int = 15, seed: int = 115) -> tuple[list[str], list[str]]:
    """Fixed random split: `n_dev` policies for prompt work, the rest held out as test."""
    ids = sorted(policy_ids)
    random.Random(seed).shuffle(ids)
    return sorted(ids[:n_dev]), sorted(ids[n_dev:])
