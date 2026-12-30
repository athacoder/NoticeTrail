import asyncio

from mcp import Client
from test_ask import desk, reader

from noticetrail.server import build


def call(tool, **arguments):
    async def go():
        async with Client(build(desk(reader("")))) as client:
            listed = await client.list_tools()
            assert {t.name for t in listed.tools} == {"search_policy", "query_facts"}
            assert all(t.annotations.read_only_hint for t in listed.tools)
            return await client.call_tool(tool, arguments)

    return asyncio.run(go())


def test_search_reads_the_policy_of_the_day():
    got = call("search_policy", app="Paytm", question="How long are records kept?", on="2025-12-31")
    assert not got.is_error and got.structured_content["policy_seen_on"] == "2025-10-01"
    assert "two years" in got.structured_content["sections"][0]["text"]


def test_a_question_that_cannot_be_looked_up_says_why():
    for arguments, why in (
        ({"app": "Nobody", "question": "?"}, "Not one known app"),
        ({"app": "Paytm", "question": "?", "on": "yesterday"}, "must be a date"),
        ({"app": "Paytm", "question": "?", "on": "2020-01-01"}, "no copy"),
    ):
        got = call("search_policy", **arguments)
        assert got.is_error and why in got.content[0].text


def test_the_guard_holds_for_an_assistant_too():
    got = call("query_facts", sql="SELECT COUNT(*) FROM apps")
    assert got.structured_content["rows"] == [[6]]
    for sql in ("DROP TABLE apps", "SELECT * FROM sqlite_master", "SELECT 1; SELECT 2"):
        got = call("query_facts", sql=sql)
        assert got.is_error and "Refused" in got.content[0].text
