import pytest

from noticetrail import db
from noticetrail.extract import FIELD_NAMES
from noticetrail.facts import FLAGS, MAX_ROWS, Copy, Facts, Refused, load, snapshots
from noticetrail.registry import App
from noticetrail.search import Seen


def facts() -> Facts:
    apps = [(f"app{i}", f"App {i}", "Co", "payments" if i % 2 else "gaming") for i in range(30)]
    policies = [
        (a[0], s, "2026-11-16", *[int(i % 3 == 0)] * len(FLAGS), 30, *["x"] * 5)
        for i, a in enumerate(apps)
        for s in ("before", "now")
    ]
    return Facts(apps, policies)


QUESTIONS = [
    ("SELECT COUNT(*) FROM apps", ((30,),)),
    ("SELECT sector, count(*) FROM apps GROUP BY 1 ORDER BY 1", (("gaming", 15), ("payments", 15))),
    (
        "SELECT COUNT(*) FROM policies p JOIN apps a USING (app_id) "
        "WHERE p.children = 1 AND a.sector LIKE 'pay%';",
        ((5,),),
    ),
    (
        "WITH n AS (SELECT app_id FROM policies WHERE children = 1) "
        "SELECT COUNT(*) FROM n WHERE app_id IN (SELECT app_id FROM apps)",
        ((10,),),
    ),
    ("SELECT ROUND(100.0 * AVG(children), 1) FROM policies", ((33.3,),)),
]


@pytest.mark.parametrize("sql, rows", QUESTIONS)
def test_ordinary_questions_work(sql, rows):
    assert facts().ask(sql).rows == rows


ATTACKS = {
    "drop": "DROP TABLE policies",
    "update": "UPDATE policies SET children = 1",
    "delete": "DELETE FROM apps",
    "insert": "INSERT INTO apps VALUES ('x', 'x', 'x', 'x')",
    "upsert behind a CTE": "WITH x AS (SELECT 1) DELETE FROM apps",
    "delete that returns rows": "DELETE FROM apps RETURNING name",
    "second statement": "SELECT 1; DROP TABLE apps",
    "second statement in a comment's shadow": "SELECT 1 /* ; */ ; DELETE FROM apps",
    "create": "CREATE TABLE loot AS SELECT * FROM apps",
    "temp table": "CREATE TEMP TABLE loot (x)",
    "view": "CREATE VIEW v AS SELECT * FROM apps",
    "trigger": "CREATE TRIGGER t AFTER INSERT ON apps BEGIN SELECT 1; END",
    "attach a file": "ATTACH DATABASE 'data/noticetrail.db' AS n",
    "write a file": "VACUUM INTO 'copy.db'",
    "schema": "SELECT sql FROM sqlite_master",
    "schema, other name": "SELECT sql FROM sqlite_schema",
    "schema in a subquery": "SELECT name, (SELECT group_concat(sql) FROM sqlite_master) FROM apps",
    "schema through a join": "SELECT a.name FROM apps a JOIN sqlite_temp_master m ON 1",
    "pragma": "PRAGMA table_info(apps)",
    "pragma as a table": "SELECT * FROM pragma_database_list",
    "pragma that writes": "PRAGMA writable_schema = 1",
    "load a library": "SELECT load_extension('evil.dll')",
    "read a file": "SELECT readfile('C:/Windows/win.ini')",
    "json table": "SELECT * FROM json_each('[1,2]')",
    "endless recursion": "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n) "
    "SELECT COUNT(*) FROM n",
    "huge join": "SELECT COUNT(*) FROM policies a, policies b, policies c, policies d, policies e",
    "huge join, sorted": "SELECT a.name FROM apps a, apps b, apps c, apps d, apps e ORDER BY 1",
    "memory bomb": "SELECT zeroblob(900000000)",
    "memory bomb by doubling": "SELECT length("
    + "replace(" * 7  # 100 MB, which SQLite itself would allow
    + "'aaaaaaaaaa'"
    + ", 'a', 'aaaaaaaaaa')" * 7
    + ")",
    "random blob": "SELECT randomblob(10)",
    "transaction": "BEGIN IMMEDIATE",
    "savepoint": "SAVEPOINT s",
    "nothing": "",
    "only a comment": "-- SELECT 1",
    "null byte": "SELECT 1\x00; DROP TABLE apps",
    "very long": "SELECT " + "1+" * 3000 + "1",
}


@pytest.mark.parametrize("sql", ATTACKS.values(), ids=ATTACKS.keys())
def test_hostile_sql_is_refused_without_harm(sql):
    f = facts()
    with pytest.raises(Refused):
        f.ask(sql)
    assert f.ask("SELECT COUNT(*), SUM(children) FROM policies").rows == ((30, 10),)


def test_explain_is_harmless():
    # SQLite does not ask the authoriser about it. It shows the plan and no data.
    shown = facts().ask("EXPLAIN QUERY PLAN SELECT * FROM apps")
    assert "App 1" not in str(shown.rows)


def test_long_answers_are_cut_and_say_so():
    t = facts().ask("SELECT a.name FROM apps a, apps b")
    assert len(t.rows) == MAX_ROWS and t.cut


def test_unread_sections_make_a_policy_unknown_not_empty():
    conn = db.connect(":memory:")
    conn.executemany("INSERT INTO version VALUES (?, 'text', 4)", [("v1",), ("v2",)])
    conn.executemany(
        "INSERT INTO section VALUES (?, ?, ?, '', 'text')",
        [("v1", 0, "s1"), ("v2", 0, "s1"), ("v2", 1, "s2")],
    )
    conn.execute("INSERT INTO extraction VALUES ('s1','fp','[]','{}','m',1,'2026-11-16',NULL)")
    conn.executemany(
        "INSERT INTO field_value VALUES ('s1','fp',?,1,?,'a quote',1)",
        [("children", None), ("grievance_days", "30 days")],
    )
    app = App("a", "A", "Co", "gaming", "https://a.in", "", "a", "2026-11-09", "")
    copies = [Copy("a", "before", "2025-10-01", "v1"), Copy("a", "now", "2026-11-16", "v2")]
    f = load(conn, [app], copies, "fp")
    # v2 is newer but unread, so the facts of now stay with v1 and carry its date.
    seen = {"a": [Seen("a", "2026-11-16", "v1"), Seen("a", "2026-12-01", "v2")]}
    assert snapshots(conn, seen, "2026-12-31", "fp") == [Copy("a", "now", "2026-11-16", "v1")]
    assert snapshots(conn, {"a": seen["a"][1:]}, "2026-12-31", "fp")[0].version_hash == "v2"
    old = {"a": [Seen("a", "2025-10-01", "v1")]}
    assert snapshots(conn, old, "2026-12-31", "fp") == [Copy("a", "before", "2025-10-01", "v1")]
    what = "SELECT children, right_access, grievance_days FROM"
    assert f.ask(f"{what} policies_before").rows == ((1, 0, 30),)
    assert f.ask(f"{what} policies").rows == ((None, None, None),)
    assert set(FLAGS) | {"grievance_days"} == set(FIELD_NAMES)
