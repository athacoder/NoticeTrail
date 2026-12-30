"""Group B extraction: DPDP-observable facts per section, each backed by a checked quote.

One model call per section asks only for the fields whose trigger words appear in it.
Every result is cached under (section hash, fingerprint); the fingerprint covers the
prompt, the field definitions, the triggers, the schema and the model identity, so any
change to those re-extracts and nothing else does.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .llm import Model
from .parse import normalise

SCHEMA_VERSION = 1


@dataclass(frozen=True)
class Field:
    name: str
    definition: str
    trigger: str  # regex; the field is asked only of sections that match it
    detail: str | None = None  # what `detail` holds, if the field has one


FIELDS: tuple[Field, ...] = (
    Field(
        "mentions_dpdp",
        "The text names India's Digital Personal Data Protection Act, 2023 or the DPDP "
        "Rules, 2025.",
        r"digital\s+personal\s+data\s+protection|\bdpdp",
    ),
    Field(
        "right_access",
        "The text tells users they can ask for or obtain a summary or copy of their personal "
        "data, or information about how it is processed. A sentence that only says what the "
        "company collects or uses is not a right of access.",
        r"\baccess|summary|copy of",
    ),
    Field(
        "right_correction_erasure",
        "The text tells users they can correct, complete, update or erase their personal "
        "data, or ask for that.",
        r"correct|rectif|eras|delet|updat",
    ),
    Field(
        "right_nomination",
        "The text tells users they can nominate another person to exercise their rights if "
        "they die or become incapable.",
        r"nominat",
    ),
    Field(
        "board_complaint",
        "The text tells users they can complain to the Data Protection Board of India. The "
        "Board must be named; a company email or grievance officer is not the Board.",
        r"\bboard\b",
    ),
    Field(
        "contact_person",
        "The text names a Data Protection Officer or another person or office whose contact "
        "details are given for questions about personal data. A grievance officer counts "
        "only if the text says they also answer privacy questions.",
        r"data\s+protection\s+officer|\bdpo\b|contact|questions|queries",
        "the person's name or title and their email, as written",
    ),
    Field(
        "grievance_officer",
        "The text names a grievance officer (by name or title) for complaints.",
        r"grievance",
        "the grievance officer's name or title, as written",
    ),
    Field(
        "grievance_days",
        "The text states how many days the company takes to respond to or resolve a "
        "grievance or complaint.",
        r"grievance|complain|redress",
        "the number of days, as digits only",
    ),
    Field(
        "retention_stated",
        "The text says how long personal data is kept, or the rule that decides it (for "
        "example 'until the purpose is served' or 'as required by law'). Cookie lifetimes "
        "and lists of purposes are not retention statements.",
        r"retain|retention|\bkeep\b|\bkept\b|stor(e|ed|age)\b|delet",
        "the period or rule, in a few words",
    ),
    Field(
        "children",
        "The text sets a rule about children or minors using the service or about their "
        "data (for example an age limit or parental consent). A bare definition of the word "
        "'child' is not enough.",
        r"child|minor|parent|guardian|under\s+the\s+age|below\s+the\s+age|years\s+of\s+age",
    ),
    Field(
        "cross_border",
        "The text says personal data may be transferred to, stored in, or processed in a "
        "country outside India. A statement that data stays in India, or about which courts "
        "have jurisdiction, is not a transfer abroad.",
        r"outside\s+india|cross[-\s]border|abroad|overseas|other\s+countr|jurisdiction",
    ),
    Field(
        "consent_manager",
        "The text mentions a Consent Manager as defined in the DPDP Act.",
        r"consent\s+manager",
    ),
    Field(
        "withdraw_consent",
        "The text tells users how they can withdraw consent they gave.",
        r"withdraw|revok|opt[-\s]?out",
        "how to withdraw, in a few words",
    ),
    Field(
        "last_updated",
        "The text states the date the policy was last updated or became effective.",
        r"updated|effective|revised|amended|modified",
        "the date as written",
    ),
)
FIELD_NAMES = tuple(f.name for f in FIELDS)

# These facts need a name to appear. The quote check cannot see that: the model once gave a
# water board, quoted correctly, as the Data Protection Board. Applied when sections are rolled
# up, so stored output stays valid and the rule is not part of the fingerprint.
NAMES = {
    "mentions_dpdp": re.compile(r"digital\s+personal\s+data\s+protection|\bdpdp", re.I),
    "board_complaint": re.compile(r"data\s+protection\s+board", re.I),
    "right_nomination": re.compile(r"\bnominat", re.I),
    "consent_manager": re.compile(r"consent\s+manager", re.I),
}

SYSTEM = """You read one section of a privacy policy and record observable facts.

For each requested field:
- "present": true only if this section itself states the fact as defined. If it does not,
  or only defines a term without stating the fact, present is false.
- "evidence": when present is true, copy ONE complete sentence from the section, character
  for character, that states the fact. Do not shorten, paraphrase or join sentences. When
  present is false, evidence is "".
- "detail": only where the field asks for one; otherwise null.

Field definitions:
{definitions}"""


def _definitions(fields: list[Field]) -> str:
    lines = []
    for f in fields:
        extra = f" Detail: {f.detail}." if f.detail else ""
        lines.append(f"- {f.name}: {f.definition}{extra}")
    return "\n".join(lines)


def schema_for(fields: list[Field]) -> dict[str, Any]:
    def one(f: Field) -> dict[str, Any]:
        detail = {"type": ["string", "null"]} if f.detail else {"type": "null"}
        return {
            "type": "object",
            "properties": {
                "present": {"type": "boolean"},
                "evidence": {"type": "string"},
                "detail": detail,
            },
            "required": ["present", "evidence", "detail"],
        }

    return {
        "type": "object",
        "properties": {f.name: one(f) for f in fields},
        "required": [f.name for f in fields],
    }


def route(text: str) -> list[Field]:
    return [f for f in FIELDS if re.search(f.trigger, text, re.I)]


def user_prompt(heading: str, text: str) -> str:
    # Heading and text last, so the fixed instructions form a shared prompt prefix.
    return f"Section heading: {heading or '(none)'}\n\nSection text:\n{text}"


def fingerprint(model_identity: str) -> str:
    spec = {
        "schema_version": SCHEMA_VERSION,
        "system": SYSTEM,
        "fields": [(f.name, f.definition, f.trigger, f.detail) for f in FIELDS],
        "model": model_identity,
    }
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]


def _squash(s: str) -> str:
    return " ".join(normalise(s).split()).casefold()


def evidence_ok(quote: str, section_text: str) -> bool:
    """The quote must appear in the section after the same normalisation (Unicode, quotes,
    dashes, whitespace, case). Case is ignored because models re-case words; nothing else
    is forgiven."""
    q = _squash(quote).strip(" .;")
    return len(q) >= 10 and q in _squash(section_text)


@dataclass
class FieldValue:
    field: str
    present: bool
    detail: str | None
    evidence: str
    evidence_ok: bool


def check(data: dict[str, Any], asked: list[Field], section_text: str) -> list[FieldValue]:
    out = []
    for f in asked:
        v = data.get(f.name) or {}
        present = bool(v.get("present"))
        evidence = str(v.get("evidence") or "")
        detail = v.get("detail") if f.detail else None
        out.append(
            FieldValue(
                f.name,
                present,
                None if detail is None else str(detail),
                evidence,
                present and evidence_ok(evidence, section_text),
            )
        )
    return out


# --- Database ---------------------------------------------------------------------------

# Rough characters per token for English policy text; deliberately low so the guard errs
# toward refusing. Ollama cuts an over-long prompt silently, so this check is the only one.
CHARS_PER_TOKEN = 3.0
OUTPUT_ALLOWANCE = 1024


# A section counts as extracted under a fingerprint only if the call succeeded, or was
# refused as too long (a property of the text, so retrying cannot help). A failed call
# (Ollama down, timeout) is retried on the next run instead of reading as "field absent".
DONE_SQL = """SELECT 1 FROM extraction e
              WHERE e.section_hash = s.section_hash AND e.fingerprint = ?
                AND (e.error IS NULL OR e.error = 'too_long')"""


@dataclass
class ExtractStats:
    sections: int = 0
    cached: int = 0
    called: int = 0
    no_fields: int = 0
    too_long: int = 0
    errors: int = 0


def extract_pending(
    conn: sqlite3.Connection,
    model: Model,
    num_ctx: int = 8192,
    version_hashes: list[str] | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> ExtractStats:
    """Extract every distinct section (of the given versions, or all) not yet extracted
    under the current fingerprint. Sequential and resumable: each result is committed."""
    if version_hashes == []:
        return ExtractStats()
    fp = fingerprint(model.identity())
    where = ""
    params: list[Any] = [fp]
    if version_hashes is not None:
        where = f"AND s.version_hash IN ({','.join('?' * len(version_hashes))})"
        params += version_hashes
    rows = conn.execute(
        f"""SELECT s.section_hash, MIN(s.heading) AS heading, MIN(s.text) AS text
            FROM section s
            WHERE NOT EXISTS ({DONE_SQL})
            {where}
            GROUP BY s.section_hash""",
        params,
    ).fetchall()
    stats = ExtractStats(sections=len(rows))
    stats.cached = conn.execute(
        "SELECT COUNT(*) FROM extraction WHERE fingerprint = ?", (fp,)
    ).fetchone()[0]
    for i, row in enumerate(rows):
        asked = route(row["text"])
        prompt = user_prompt(row["heading"], row["text"])
        system = SYSTEM.format(definitions=_definitions(asked))
        error, output, latency = None, None, None
        if not asked:
            stats.no_fields += 1
            output = {}
        elif (len(system) + len(prompt)) / CHARS_PER_TOKEN + OUTPUT_ALLOWANCE > num_ctx:
            stats.too_long += 1
            error = "too_long"
        else:
            try:
                reply = model.chat_json(system, prompt, schema_for(asked))
                output, latency = reply.data, reply.latency_ms
                stats.called += 1
            except Exception as e:  # noqa: BLE001 - recorded per section, the run goes on
                stats.errors += 1
                error = f"{type(e).__name__}: {e}"[:300]
        values = check(output, asked, row["text"]) if output is not None else []
        with conn:
            # Replaces a failed attempt from an earlier run (see DONE_SQL).
            conn.execute(
                "DELETE FROM field_value WHERE section_hash = ? AND fingerprint = ?",
                (row["section_hash"], fp),
            )
            conn.execute(
                """INSERT OR REPLACE INTO extraction (section_hash, fingerprint, asked, output,
                   model, latency_ms, created_at, error) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    row["section_hash"],
                    fp,
                    json.dumps([f.name for f in asked]),
                    None if output is None else json.dumps(output, ensure_ascii=False),
                    model.name,
                    latency,
                    dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                    error,
                ),
            )
            conn.executemany(
                """INSERT INTO field_value (section_hash, fingerprint, field, present, detail,
                   evidence, evidence_ok) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                [
                    (row["section_hash"], fp, v.field, v.present, v.detail, v.evidence,
                     v.evidence_ok)
                    for v in values
                ],
            )  # fmt: skip
        if progress:
            progress(i + 1, len(rows))
    return stats


def policy_fields(conn: sqlite3.Connection, version_hash: str, fp: str) -> dict[str, FieldValue]:
    """Roll sections up to the policy: a field is present if any section states it with a
    quote that passed the check. Detail and quote come from the first such section.
    Naming the Act is a matter of words, so the text decides it and the model is not asked."""
    out: dict[str, FieldValue] = {}
    rows = conn.execute(
        """SELECT fv.*, s.text FROM section s
           JOIN field_value fv ON fv.section_hash = s.section_hash AND fv.fingerprint = ?
           WHERE s.version_hash = ? AND fv.present AND fv.evidence_ok
           ORDER BY s.ord""",
        (fp, version_hash),
    ).fetchall()
    for r in rows:
        needed = NAMES.get(r["field"])
        if r["field"] not in out and (needed is None or needed.search(r["text"])):
            out[r["field"]] = FieldValue(r["field"], True, r["detail"], r["evidence"], True)
    out.pop("mentions_dpdp", None)
    for (text,) in conn.execute(
        "SELECT text FROM section WHERE version_hash = ? ORDER BY ord", (version_hash,)
    ):
        line = next((x for x in text.splitlines() if NAMES["mentions_dpdp"].search(x)), None)
        if line is not None:
            out["mentions_dpdp"] = FieldValue("mentions_dpdp", True, None, line.strip(), True)
            break
    for name in FIELD_NAMES:
        out.setdefault(name, FieldValue(name, False, None, "", False))
    return out
