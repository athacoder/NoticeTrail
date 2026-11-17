"""Seeded edits: meaningful ones must be detected, cosmetic ones must not be."""

from __future__ import annotations

from noticetrail.changes import changed_lines, policy_lines, section_diff
from noticetrail.parse import normalise, sectionise, version_hash

BASE = "\n\n".join(
    [
        "# Privacy Policy",
        "Last updated: 1 October 2025",
        "## Information we collect\n\n" + "We collect your name, mobile number and PAN. " * 6,
        "## Retention\n\nWe retain your data for 5 years after you close your account, as "
        "required by RBI. After that we delete it from our systems and backups.",
        "## Grievance Officer\n\nOur Grievance Officer is Ms. Priya Nair (grievance@demo.in). "
        "We will resolve your complaint within 30 days of receiving it, and keep you informed.",
        "## Children\n\nOur services are not meant for persons below 18 years of age, and we "
        "do not knowingly collect their personal data without verifiable parental consent.",
    ]
)


def secs(text: str):
    return sectionise(normalise(text), min_chars=100)


def detect(edited: str) -> bool:
    if version_hash(normalise(edited)) == version_hash(normalise(BASE)):
        return False
    return section_diff(secs(BASE), secs(edited)).changed


MEANINGFUL = {
    "add nomination": BASE + "\n\n## Nomination\n\nYou may nominate another individual to "
    "exercise your rights in the event of your death or incapacity, by writing to us.",
    "remove retention": BASE.replace(
        "We retain your data for 5 years after you close your account, as required by RBI. ",
        "",
    ),
    "30 to 90 days": BASE.replace("within 30 days", "within 90 days"),
    "change contact": BASE.replace("grievance@demo.in", "dpo@demo.in"),
    "delete children": BASE.split("\n\n## Children")[0],
}
COSMETIC = {
    # Source-line rewrapping is collapsed earlier, in html_to_text (see test_parse).
    "extra spaces and blank lines": BASE.replace(". ", ".   ").replace("\n\n", "\n\n\n\n"),
    "last updated date": BASE.replace("1 October 2025", "9 November 2026"),
    "curly quotes": BASE.replace("'", "’"),
}


def test_meaningful_edits_are_detected() -> None:
    missed = [name for name, text in MEANINGFUL.items() if not detect(text)]
    assert missed == []


def test_cosmetic_edits_are_ignored() -> None:
    flagged = [name for name, text in COSMETIC.items() if detect(text)]
    assert flagged == []


def test_reordered_sections_are_a_move_not_a_change() -> None:
    parts = BASE.split("\n\n## ")
    reordered = "\n\n## ".join([parts[0], parts[3], parts[1], parts[2], parts[4]])
    d = section_diff(secs(BASE), secs(reordered))
    assert not d.changed and d.unchanged == len(secs(BASE)) and d.moved


def test_policy_lines_keep_meaningful_edits() -> None:
    base = normalise(BASE)
    missed = [name for name, text in MEANINGFUL.items() if not policy_lines(base, normalise(text))]
    assert missed == []


CHROME = {
    "ticker": ("- ACME Ltd ₹1,038.85 22.85 (2.25%)", "- ACME Ltd ₹1,041.10 25.10 (2.47%)"),
    "playlist": ("Morning Ragas Vol 2", "Monsoon Love Hits"),
    "banner": (
        "Festive offer: 20% off all plans until Sunday!",
        "Our phone lines may be slow today. Visit a branch or call the toll-free number.",
    ),
    "link bar": (
        "Terms | Disclaimers | Privacy Policy | Grievances | Careers",
        "Terms | Disclaimers | Privacy Policy | Grievances | Careers | Blog",
    ),
    "heading level": ("### Privacy Policy\n\n.", "# Privacy Policy"),
    "date line": ("- Monday, November 09, 2026", "- Monday, November 16, 2026"),
}


def test_policy_lines_ignore_page_chrome() -> None:
    flagged = []
    for name, (old, new) in CHROME.items():
        a, b = normalise(f"{BASE}\n\n{old}"), normalise(f"{BASE}\n\n{new}")
        if policy_lines(a, b):
            flagged.append(name)
    assert flagged == []


def test_modified_section_is_paired_and_diffed() -> None:
    d = section_diff(secs(BASE), secs(MEANINGFUL["30 to 90 days"]))
    assert len(d.modified) == 1 and not d.added and not d.removed
    old, new, _ = d.modified[0]
    lines = changed_lines(old.text, new.text)
    assert any("90 days" in x for x in lines if x.startswith("+"))
