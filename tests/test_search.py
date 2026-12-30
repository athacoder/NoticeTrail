import numpy as np

from noticetrail import search as se
from noticetrail.db import connect
from noticetrail.parse import PARSER_VERSION
from noticetrail.search import Index, Passage, Seen

POLICY = "Our privacy policy says how personal data is used. " * 60


def page(conn, run, kind, app, text, when, capture=None):
    conn.execute(
        "INSERT OR IGNORE INTO run (id, kind, started_at) VALUES (?, ?, ?)", (run, kind, when)
    )
    sha = f"{app}{run}{len(text)}"
    conn.execute(
        """INSERT INTO fetch (run_id, app_id, requested_url, fetched_at, outcome, method, sha256,
           capture_ts) VALUES (?, ?, 'u', ?, 'ok', 'http', ?, ?)""",
        (run, app, when, sha, capture),
    )
    conn.execute("INSERT OR IGNORE INTO version VALUES (?, ?, ?)", (sha, text, len(text)))
    conn.execute(
        "INSERT INTO page (sha256, parser_version, version_hash, n_chars) VALUES (?, ?, ?, ?)",
        (sha, PARSER_VERSION, sha, len(text)),
    )
    return sha


def test_history_dates_archive_copies_by_capture_and_drops_other_pages():
    conn = connect(":memory:")
    old = page(conn, 1, "wayback", "a", POLICY, "2026-11-09T06:00:00", "20251001120000")
    page(conn, 2, "live", "a", POLICY + "Shell.", "2026-11-16T06:00:00")
    new = page(conn, 2, "live", "a", POLICY + "The whole policy.", "2026-11-16T06:01:00")
    page(conn, 2, "live", "b", "Page not found. " * 60, "2026-11-16T06:00:00")
    got = se.history(conn)
    assert got == {"a": [Seen("a", "2025-10-01", old), Seen("a", "2026-11-16", new)]}

    assert se.as_of(got["a"], "2025-09-30") is None
    assert se.as_of(got["a"], "2025-10-01").version_hash == old
    assert se.as_of(got["a"], "2026-11-15").version_hash == old
    assert se.as_of(got["a"], "2030-01-01").version_hash == new


TEXTS = [
    "Cookies help us remember you.",
    "You may withdraw your consent by email.",
    "Children under 18 may not use the app.",
]


def index(vectors=None):
    return Index([Passage("a", f"s{i}", "", t) for i, t in enumerate(TEXTS)], vectors)


def test_keyword_search_ranks_by_words_and_survives_any_input():
    assert index().keyword("How do I withdraw consent?")[0] == 1
    assert index().keyword("withdrawing")[0] == 1  # stemmed
    assert index().keyword("what is it?") == []  # nothing but small words
    for odd in [
        '"',
        "a AND (",
        "consent* NEAR/2 OR",
        "body:consent",
        "' ; DROP TABLE t",
        "-consent",
    ]:
        index().keyword(odd)


def test_vector_and_merged_search():
    def embed(texts):
        assert all(t.startswith("search_query: ") for t in texts)
        return np.array([[0.0, 0.2, 5.0]], dtype=np.float32)

    i = index(np.eye(3, dtype=np.float32))
    assert i.vector("anything", embed) == [2, 1, 0]
    assert se.fuse([[1, 0], [2, 1, 0]])[0] == 1  # near the top of both beats the top of one
    assert set(i.both("withdraw consent", embed)) == {0, 1, 2}


def test_each_section_is_embedded_once():
    conn = connect(":memory:")
    calls = []

    def embed(texts):
        calls.append(list(texts))
        return np.array([[len(t), 1.0] for t in texts], dtype=np.float32)

    a, b, twin = Passage("a", "s1", "H", "one"), Passage("a", "s2", "", "two"), None
    twin = Passage("b", "s1", "H", "one")
    got = se.section_vectors(conn, [a, b, twin], embed)
    assert calls == [["search_document: H\none", "search_document: \ntwo"]]
    assert np.allclose(np.linalg.norm(got, axis=1), 1) and np.array_equal(got[0], got[2])
    assert np.array_equal(se.section_vectors(conn, [b], embed)[0], got[1]) and len(calls) == 1
