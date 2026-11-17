from __future__ import annotations

from hypothesis import given
from hypothesis import strategies as st

from noticetrail.parse import (
    html_to_text,
    normalise,
    raw_to_text,
    sectionise,
    version_hash,
)

PAGE = b"""<html><head><title>t</title><script>var x = 1;</script></head><body>
<nav>Home | About | Login</nav>
<div id="cookie-banner" class="cookie-consent-bar">We use cookies. Accept?</div>
<main><header><h1>Privacy Policy</h1></header><p>Last updated: 1 October 2025</p>
<h2>1. Information we collect</h2><p>We collect your name,&nbsp;phone and <b>location</b>.</p>
<ul><li>Name</li><li>Email</li><li><p>Phone</p></li></ul>
<div aria-hidden="true" class="accordion-panel">
<p>Retention: we keep KYC data for 5 years.</p></div>
<h2>2. Grievance Officer</h2><p>Mr. A. Kumar &#8211; grievance@demo.in. We respond within
30 days.</p>
<table><tr><th>Data</th><th>Period</th></tr><tr><td>KYC</td><td>5 years</td></tr></table>
</main><footer>Copyright 2026 Demo. All rights reserved.</footer></body></html>"""


def test_html_keeps_every_list_item_and_drops_chrome() -> None:
    text = normalise(html_to_text(PAGE))
    for kept in ("- Name", "- Email", "- Phone", "# Privacy Policy", "## 2. Grievance Officer"):
        assert kept in text.split("\n"), kept
    assert "Retention: we keep KYC data for 5 years." in text
    assert "| KYC | 5 years" in text
    assert "Mr. A. Kumar - grievance@demo.in. We respond within 30 days." in text
    for dropped in ("Home | About", "We use cookies", "All rights reserved", "var x"):
        assert dropped not in text, dropped


def test_main_wins_over_a_bigger_mega_menu() -> None:
    menu = "".join(f"<li><a>Product {i}</a></li>" for i in range(2000))
    policy = "<p>" + "We collect your PAN for KYC. " * 30 + "</p>"
    page = f"<html><body><header><ul>{menu}</ul></header><main>{policy}</main></body></html>"
    text = html_to_text(page.encode())
    assert "We collect your PAN" in text
    assert "Product 7" not in text


def test_chrome_holding_most_of_the_page_is_kept() -> None:
    # What libxml2 builds from a page whose <header> is never closed.
    policy = "<p>" + "We share data with our lending partners. " * 30 + "</p>"
    page = f"<html><body><header><a>Home</a>{policy}</header></body></html>"
    assert "lending partners" in html_to_text(page.encode())


def test_cloudflare_masked_email_is_decoded() -> None:
    key = 0x42
    encoded = f"{key:02x}" + "".join(f"{ord(c) ^ key:02x}" for c in "dpo@demo.in")
    page = (
        '<html><body><p>Write to <a href="/cdn-cgi/l/email-protection">'
        f'<span class="__cf_email__" data-cfemail="{encoded}">[email&#160;protected]</span>'
        '</a>.</p><p><span data-cfemail="zz">[email protected]</span></p></body></html>'
    ).encode()
    text = normalise(html_to_text(page))
    assert "Write to dpo@demo.in." in text
    assert "[email protected]" in text  # malformed value left alone


def test_comments_are_skipped() -> None:
    page = b"<html><body><p>Keep <!-- hidden note --> this.</p></body></html>"
    assert normalise(html_to_text(page)) == "Keep this."


def test_policy_cookie_section_is_not_mistaken_for_a_banner() -> None:
    body = "We use cookies to keep you signed in. " * 60
    page = f'<html><body><div class="cookie-notice">{body}</div></body></html>'.encode()
    assert "keep you signed in" in html_to_text(page)


def test_volatile_lines_do_not_change_the_hash() -> None:
    a = "# Privacy\n\nLast updated: 1 October 2025\n\nWe collect your name."
    b = "# Privacy\n\nLast updated: 9 November 2026\n\nWe collect your name."
    c = "# Privacy\n\nLast updated: 1 October 2025\n\nWe collect your email."
    assert version_hash(a) == version_hash(b)
    assert version_hash(a) != version_hash(c)
    lic_old = "# Privacy\n\nPage Last Update Date : Mon, 23 Oct 2023 08:42:07 +0000\n\nText."
    lic_new = "# Privacy\n\nPage Last Update Date : 23/10/2023\n\nText."
    assert version_hash(lic_old) == version_hash(lic_new)


def test_whitespace_and_quote_variants_hash_the_same() -> None:
    a = normalise("We  don’t sell data.\n\n\n\nContact   us.")
    b = normalise("We don't sell data.\n\nContact us.  ")
    assert a == b
    assert version_hash(a) == version_hash(b)


def test_plain_text_and_garbage_inputs() -> None:
    assert raw_to_text(b"hello", "text/plain") == "hello"
    assert raw_to_text(b"", "text/html") == ""
    assert raw_to_text(b"%PDF-broken", "application/pdf") == ""


text_st = st.text(
    alphabet=st.characters(min_codepoint=9, max_codepoint=0x2FFF, exclude_categories=("Cs",)),
    max_size=600,
)


@given(text_st)
def test_normalise_is_idempotent(s: str) -> None:
    once = normalise(s)
    assert normalise(once) == once


words = st.lists(st.from_regex(r"[A-Za-z]{1,12}[.,;]?", fullmatch=True), min_size=1, max_size=40)
block_st = st.one_of(
    words.map(" ".join),
    words.map(lambda w: "## " + " ".join(w[:5])),
    words.map(lambda w: "- " + " ".join(w)),
)


@given(st.lists(block_st, max_size=40), st.integers(min_value=40, max_value=500))
def test_sectioning_never_loses_or_duplicates_text(blocks: list[str], max_chars: int) -> None:
    text = normalise("\n\n".join(blocks))
    sections = sectionise(text, max_chars=max_chars, min_chars=30)
    assert " ".join(s.text for s in sections).split() == text.split()
    assert all(len(s.text) <= max_chars for s in sections)


def test_long_paragraph_splits_at_sentences() -> None:
    para = " ".join(f"Sentence number {i} is here." for i in range(200))
    sections = sectionise(normalise(para), max_chars=500)
    assert len(sections) > 1
    assert all(s.text.endswith(".") for s in sections)
