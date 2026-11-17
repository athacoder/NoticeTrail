"""The app panel: loading and validating `data/registry/apps.csv`."""

from __future__ import annotations

import csv
import datetime as dt
import re
from collections import Counter
from dataclasses import dataclass, fields
from pathlib import Path
from urllib.parse import urlsplit

SECTORS = (
    "payments",
    "banking_lending",
    "investing",
    "insurance",
    "ecommerce",
    "food_quick_commerce",
    "travel_mobility",
    "health_pharmacy",
    "education",
    "social_content",
    "gaming",
    "jobs_services",
    "government",
)

_APP_ID = re.compile(r"^[a-z0-9][a-z0-9-]{1,40}$")


@dataclass(frozen=True)
class App:
    app_id: str
    name: str
    company: str
    sector: str
    policy_url: str
    url_source: str
    policy_group: str
    added_on: str
    notes: str


COLUMNS = tuple(f.name for f in fields(App))


def load(path: Path) -> list[App]:
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError(f"{path}: header must be {','.join(COLUMNS)}")
        return [App(**{k: (v or "").strip() for k, v in row.items()}) for row in reader]


def validate(apps: list[App]) -> list[str]:
    """Return one message per problem; an empty list means the panel is valid."""
    problems: list[str] = []
    for app_id, n in Counter(a.app_id for a in apps).items():
        if n > 1:
            problems.append(f"{app_id}: duplicate app_id ({n} rows)")
    for a in apps:
        if not _APP_ID.match(a.app_id):
            problems.append(f"{a.app_id!r}: app_id must be lowercase letters, digits and '-'")
        if not a.name or not a.company:
            problems.append(f"{a.app_id}: name and company are required")
        if a.sector not in SECTORS:
            problems.append(f"{a.app_id}: unknown sector {a.sector!r}")
        parts = urlsplit(a.policy_url)
        if parts.scheme != "https" or not parts.hostname:
            problems.append(f"{a.app_id}: policy_url must be an https URL")
        if not a.policy_group:
            problems.append(f"{a.app_id}: policy_group is required (use the app_id if unshared)")
        try:
            dt.date.fromisoformat(a.added_on)
        except ValueError:
            problems.append(f"{a.app_id}: added_on must be YYYY-MM-DD")
    return problems


def sector_counts(apps: list[App]) -> dict[str, int]:
    counts = Counter(a.sector for a in apps)
    return {s: counts.get(s, 0) for s in SECTORS}
