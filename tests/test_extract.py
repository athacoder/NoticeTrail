from __future__ import annotations

from pathlib import Path
from typing import Any

from noticetrail import extract as ex
from noticetrail.db import connect
from noticetrail.llm import MockModel
from noticetrail.parse import normalise, sectionise, version_hash

GRIEVANCE = (
    "## Grievance Officer\n\nIn accordance with the IT Rules, our Grievance Officer is "
    "Mr. Rakesh Sharma, reachable at grievance@demo.in. We resolve complaints within 15 days. "
    "Please include your registered mobile number and a short description of the issue."
)
COOKIES = "## Cookies\n\n" + "We use small files to remember your settings on this site. " * 6


def honest(system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
    """Answers like a good extractor: grievance facts with real quotes, the rest absent."""
    out: dict[str, Any] = {}
    for name in schema["properties"]:
        out[name] = {"present": False, "evidence": "", "detail": None}
    if "grievance_officer" in out:
        out["grievance_officer"] = {
            "present": True,
            "evidence": "In accordance with the IT Rules, our Grievance Officer is Mr. "
            "Rakesh Sharma, reachable at grievance@demo.in.",
            "detail": "Mr. Rakesh Sharma",
        }
    if "grievance_days" in out:
        out["grievance_days"] = {
            "present": True,
            "evidence": "We resolve complaints within 15 days.",
            "detail": "15",
        }
    return out


def load_policy(conn, text: str) -> str:
    norm = normalise(text)
    vh = version_hash(norm)
    with conn:
        conn.execute("INSERT INTO version VALUES (?, ?, ?)", (vh, norm, len(norm)))
        conn.executemany(
            "INSERT INTO section VALUES (?, ?, ?, ?, ?)",
            [(vh, i, s.sha256, s.heading, s.text) for i, s in enumerate(sectionise(norm))],
        )
    return vh


def test_evidence_check() -> None:
    section = "We keep  KYC records for\n5 years, as RBI requires."
    assert ex.evidence_ok("We keep KYC records for 5 years", section)
    assert ex.evidence_ok("we keep kyc records for 5 years.", section)
    assert ex.evidence_ok("We keep KYC records for 5 years", section)
    assert not ex.evidence_ok("We keep KYC records for 7 years", section)
    assert not ex.evidence_ok("We keep KYC records, as RBI requires", section)
    assert not ex.evidence_ok("5 years", section)  # too short to be a quote


def test_routing_asks_only_triggered_fields() -> None:
    names = {f.name for f in ex.route(GRIEVANCE)}
    assert {"grievance_officer", "grievance_days"} <= names
    assert "right_nomination" not in names and "mentions_dpdp" not in names
    assert ex.route("Nothing relevant at all here.") == []


def test_extract_caches_rolls_up_and_rejects_bad_quotes(tmp_path: Path) -> None:
    conn = connect(tmp_path / "t.db")
    vh = load_policy(conn, GRIEVANCE + "\n\n" + COOKIES)
    model = MockModel(honest)
    s = ex.extract_pending(conn, model)
    assert s.sections == 2 and s.called == 1 and s.no_fields == 1  # cookies asks nothing

    fp = ex.fingerprint(model.identity())
    fields = ex.policy_fields(conn, vh, fp)
    assert fields["grievance_officer"].present and fields["grievance_officer"].detail
    assert fields["grievance_days"].detail == "15"
    assert not fields["right_nomination"].present

    again = ex.extract_pending(conn, model)
    assert again.sections == 0 and len(model.calls) == 1  # unchanged sections: no calls

    model.version = "2"  # a new model identity re-extracts everything
    assert ex.extract_pending(conn, model).sections == 2


def test_hallucinated_quote_is_not_counted(tmp_path: Path) -> None:
    def liar(system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        out = honest(system, user, schema)
        out["grievance_officer"]["evidence"] = "Our Grievance Officer is Ms. Priya Nair."
        return out

    conn = connect(tmp_path / "t.db")
    vh = load_policy(conn, GRIEVANCE)
    model = MockModel(liar)
    ex.extract_pending(conn, model)
    fp = ex.fingerprint(model.identity())
    row = conn.execute(
        "SELECT present, evidence_ok FROM field_value WHERE field = 'grievance_officer'"
    ).fetchone()
    assert (row["present"], row["evidence_ok"]) == (1, 0)
    assert not ex.policy_fields(conn, vh, fp)["grievance_officer"].present


def test_context_guard_refuses_oversized_sections(tmp_path: Path) -> None:
    conn = connect(tmp_path / "t.db")
    load_policy(conn, GRIEVANCE)
    model = MockModel(honest)
    s = ex.extract_pending(conn, model, num_ctx=600)
    assert s.too_long == 1 and model.calls == []
    err = conn.execute("SELECT error FROM extraction").fetchone()["error"]
    assert err == "too_long"


def test_model_errors_are_recorded_and_the_run_continues(tmp_path: Path) -> None:
    def broken(system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        raise TimeoutError("model went away")

    conn = connect(tmp_path / "t.db")
    load_policy(conn, GRIEVANCE)
    s = ex.extract_pending(conn, MockModel(broken))
    assert s.errors == 1
    assert "TimeoutError" in conn.execute("SELECT error FROM extraction").fetchone()["error"]


def test_failed_calls_are_retried_on_the_next_run(tmp_path: Path) -> None:
    def broken(system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        raise TimeoutError("model went away")

    conn = connect(tmp_path / "t.db")
    vh = load_policy(conn, GRIEVANCE)
    ex.extract_pending(conn, MockModel(broken, version="1"))
    model = MockModel(honest, version="1")  # same fingerprint, model back up
    s = ex.extract_pending(conn, model)
    assert s.called == 1 and s.errors == 0
    fields = ex.policy_fields(conn, vh, ex.fingerprint(model.identity()))
    assert fields["grievance_officer"].present
    assert conn.execute("SELECT COUNT(*) FROM extraction").fetchone()[0] == 1


def test_context_guard_counts_the_prompt_actually_sent(tmp_path: Path) -> None:
    # The guard used to assume 1,500 characters of field definitions; all 14 take ~2,400.
    norm = normalise(GRIEVANCE)
    sec = sectionise(norm)[0]
    system = ex.SYSTEM.format(definitions=ex._definitions(ex.route(sec.text)))
    need = (len(system) + len(ex.user_prompt(sec.heading, sec.text))) / ex.CHARS_PER_TOKEN
    need += ex.OUTPUT_ALLOWANCE
    for num_ctx, refused in ((int(need) - 5, 1), (int(need) + 5, 0)):
        conn = connect(tmp_path / f"{num_ctx}.db")
        load_policy(conn, GRIEVANCE)
        assert ex.extract_pending(conn, MockModel(honest), num_ctx=num_ctx).too_long == refused


def test_schema_lists_every_asked_field() -> None:
    asked = ex.route(GRIEVANCE)
    schema = ex.schema_for(asked)
    assert schema["required"] == [f.name for f in asked]
    assert schema["properties"]["grievance_officer"]["properties"]["detail"]["type"] == [
        "string",
        "null",
    ]


def test_a_named_body_or_law_must_really_be_named(tmp_path: Path) -> None:
    def eager(system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        quote = user.split("Section text:\n")[1].split(".")[0]
        return {f: {"present": True, "evidence": quote, "detail": None} for f in schema["required"]}

    water = "Pay your bill to the Bangalore Water Supply and Sewerage Board here.\n" * 5
    act = "We follow the Digital Personal Data Protection Act, 2023 in all that we do.\n" * 5
    conn = connect(tmp_path / "t.db")
    model = MockModel(eager)
    fp = ex.fingerprint(model.identity())
    vh = load_policy(conn, water)
    ex.extract_pending(conn, model)
    row = conn.execute("SELECT evidence_ok FROM field_value WHERE field = 'board_complaint'")
    assert row.fetchone()[0] == 1
    assert not ex.policy_fields(conn, vh, fp)["board_complaint"].present
    # The Act is found in the words, even when the model says nothing.
    found = ex.policy_fields(conn, load_policy(conn, act), "no such run")["mentions_dpdp"]
    assert found.present and found.evidence.startswith("We follow the Digital")
