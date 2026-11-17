"""Raw page -> normalised text -> version hash -> sections.

Bump PARSER_VERSION whenever any rule here changes what text or hash a page produces;
`noticetrail parse` then re-derives every page from the raw store.
"""

from __future__ import annotations

import hashlib
import io
import re
import unicodedata
from dataclasses import dataclass

import lxml.html
from lxml import etree

# 2: decode Cloudflare-masked email addresses
# 3: short fragments join the previous section; "Page last update" lines are volatile
PARSER_VERSION = 3

# Below this many characters of main text, a page is probably a JavaScript shell or a
# block page, not a policy. The browser fallback and the status report key off it.
SHORT_TEXT = 1500

_DROP_TAGS = {
    "script", "style", "noscript", "template", "svg", "iframe", "canvas", "nav", "header",
    "footer", "aside", "button", "select", "input", "textarea", "dialog",
}  # fmt: skip
# <form> is kept: ASP.NET pages wrap the whole page, policy included, in one form.
_DROP_ROLES = {"navigation", "banner", "contentinfo", "dialog", "alertdialog"}
_COOKIE = re.compile(r"cookie|onetrust|cookiebot|gdpr", re.I)
_BANNER = re.compile(r"banner|consent|notice|popup|modal|bar\b|bar[-_]|overlay", re.I)
_HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
_BLOCK = {
    "p", "div", "section", "article", "main", "ul", "ol", "table", "tbody", "thead", "tfoot",
    "blockquote", "pre", "dl", "dt", "dd", "address", "figure", "figcaption", "hr", "body",
    "center", "summary", "details",
}  # fmt: skip
_CHAR_MAP = str.maketrans(
    {
        "‘": "'", "’": "'", "‚": "'", "‛": "'",
        "“": '"', "”": '"', "„": '"',
        "–": "-", "—": "-", "−": "-",
        "•": "-", "●": "-", "▪": "-",
        "​": "", "⁠": "", "﻿": "", "­": "",
    }
)  # fmt: skip
# Lines that change without the policy changing. Kept in the text, left out of the hash.
_VOLATILE = re.compile(
    r"^(#+\s*)?(\(?(page\s+)?(last|recently)\s+(updated?|modified|revised|amended)"
    r"|effective\s+(date|from|as\s+of)"
    r"|updated\s+(on|as\s+of)|date\s+of\s+(last\s+)?(update|revision)|version\s*[:\d]|©|\(c\)\s*\d|copyright)",
    re.I,
)


# --- HTML and PDF to text -------------------------------------------------------------


def _text_len(el: etree._Element) -> int:
    return len(" ".join(el.text_content().split()))


def _is_cookie_banner(el: etree._Element) -> bool:
    # Short only: a policy's own "Cookie notice" section can carry the same class names.
    marker = f"{el.get('id', '')} {el.get('class', '')}"
    if not (_COOKIE.search(marker) and _BANNER.search(marker)):
        return False
    return _text_len(el) < 1500


def _inside_content(el: etree._Element) -> bool:
    return any(
        isinstance(a.tag, str) and (a.tag.lower() in ("main", "article") or a.get("role") == "main")
        for a in el.iterancestors()
    )


def _droppable(el: etree._Element) -> bool:
    # Hidden and aria-hidden elements are kept on purpose: collapsed accordion panels
    # use them, and those panels hold policy text.
    if not isinstance(el.tag, str):  # comments and processing instructions
        return False
    tag = el.tag.lower()
    if tag in ("header", "footer"):
        return not _inside_content(el)
    if tag in _DROP_TAGS:
        return True
    if (el.get("role") or "").lower() in _DROP_ROLES:
        return True
    return _is_cookie_banner(el)


def _content_root(doc: etree._Element) -> etree._Element:
    """A single <main> (or role=main, or <article>) with real text is the content, however
    large the menus around it are (Axis Bank's mega-menu is 8x its policy). A tiny one
    is a title wrapper, not the content, so it is ignored."""
    body = doc.find("body")
    root = body if body is not None else doc
    for xpath in ("//main", "//*[@role='main']", "//article"):
        found = root.xpath(xpath)
        if len(found) == 1 and _text_len(found[0]) >= 500:
            return found[0]
    return root


_WS = re.compile(r"\s+")


def _ws(s: str | None) -> str:
    # A line break in HTML source is a plain space; only tags make line breaks.
    return _WS.sub(" ", s) if s else ""


_XML_DECL = re.compile(r"^\s*<\?xml[^>]*>")
_HEX = re.compile(r"^(?:[0-9a-fA-F]{2}){2,}$")


def _cf_decode(hexstr: str) -> str | None:
    """Cloudflare email obfuscation: the page shows "[email protected]" and keeps the
    address in data-cfemail as hex bytes XOR-ed with the first byte."""
    if not _HEX.match(hexstr):
        return None
    key = int(hexstr[:2], 16)
    email = "".join(chr(int(hexstr[i : i + 2], 16) ^ key) for i in range(2, len(hexstr), 2))
    return email if "@" in email and email.isprintable() else None


def html_to_text(data: bytes) -> str:
    # Valid UTF-8 is decoded here, so a stale <meta charset> (browser-serialised pages keep
    # the original one) cannot make lxml mis-decode it; other bytes go to lxml's sniffer.
    source: str | bytes
    try:
        source = _XML_DECL.sub("", data.decode("utf-8"))
    except UnicodeDecodeError:
        source = data
    try:
        doc = lxml.html.document_fromstring(source)
    except (etree.ParserError, ValueError):
        return ""
    for el in doc.xpath("//script|//style|//noscript|//template"):
        el.drop_tree()
    for el in doc.xpath("//*[@data-cfemail]"):
        email = _cf_decode(el.get("data-cfemail", ""))
        if email:
            for child in list(el):
                el.remove(child)
            el.text = email
    root = _content_root(doc)
    total = _text_len(root)
    for el in list(root.iter()):
        # libxml2 parses HTML as HTML4 and can nest a whole page inside an unclosed
        # <header> or <nav>. Chrome never holds most of a policy page, so an element that
        # does is kept: some menu noise is better than losing the policy.
        if (
            el is not root
            and el.getparent() is not None
            and _droppable(el)
            and _text_len(el) <= 0.5 * total
        ):
            el.drop_tree()  # keeps the element's tail text
    parts: list[str] = []
    stack: list[tuple[etree._Element, bool]] = [(root, False)]
    while stack:
        el, closing = stack.pop()
        tag = el.tag.lower() if isinstance(el.tag, str) else ""
        tail = _ws(el.tail) if el is not root else ""
        if closing:
            if tag == "li" or tag == "tr":
                parts.append("\n")
            elif tag in _BLOCK or tag in _HEADINGS:
                parts.append("\n\n")
            parts.append(tail)
            continue
        if not tag:  # comment or processing instruction: keep only its tail
            parts.append(tail)
            continue
        if tag in _HEADINGS:
            text = " ".join(el.text_content().split())
            if text:
                parts.append(f"\n\n{'#' * int(tag[1])} {text}")
            stack.append((el, True))
            continue
        if tag == "li":
            parts.append("\n- ")
        elif tag in ("td", "th"):
            parts.append(" | ")
        elif tag == "br":
            parts.append("\n")
        elif tag in _BLOCK or tag == "tr":
            parts.append("\n\n" if tag != "tr" else "\n")
        parts.append(_ws(el.text))
        stack.append((el, True))
        stack.extend((child, False) for child in reversed(el))
    return "".join(parts)


def pdf_to_text(data: bytes) -> str:
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(io.BytesIO(data))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    except (PdfReadError, ValueError, KeyError):
        return ""


def raw_to_text(data: bytes, content_type: str | None) -> str:
    if (content_type or "") == "application/pdf" or data[:5] == b"%PDF-":
        return pdf_to_text(data)
    if (content_type or "") == "text/plain":
        return data.decode("utf-8", errors="replace")
    return html_to_text(data)


# --- Normalisation and hashing ---------------------------------------------------------


def normalise(text: str) -> str:
    """NFKC, plain quotes and dashes, one space between words, one blank line between
    blocks, and a bullet glued to its text. Idempotent."""
    text = unicodedata.normalize("NFKC", text).translate(_CHAR_MAP)
    lines = [" ".join(line.split()) for line in text.splitlines()]
    out: list[str] = []
    pending_bullet = False
    for line in lines:
        if line in ("-", "|", "| |"):
            pending_bullet = pending_bullet or line == "-"
            continue
        if not line:
            if out and out[-1] != "" and not pending_bullet:
                out.append("")
            continue
        if pending_bullet:
            line = line if line.startswith("- ") else f"- {line}"
            pending_bullet = False
        out.append(line)
    while out and out[-1] == "":
        out.pop()
    return "\n".join(out)


def is_volatile(line: str) -> bool:
    return len(line) < 120 and bool(_VOLATILE.match(line.lstrip("-| ")))


def version_hash(norm_text: str) -> str:
    # The parser version is part of the hash, so a rule change gives new versions (and new
    # sections) instead of silently mixing old and new sectioning under one hash.
    kept = [f"noticetrail-parser-{PARSER_VERSION}"]
    kept += [ln for ln in norm_text.split("\n") if not is_volatile(ln)]
    return hashlib.sha256("\n".join(kept).encode("utf-8")).hexdigest()


def latin_share(text: str) -> float | None:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return None
    return sum(1 for c in letters if c.isascii()) / len(letters)


# --- Sections --------------------------------------------------------------------------


@dataclass(frozen=True)
class Section:
    heading: str
    text: str  # includes the heading line, if any

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


_HEADING_LINE = re.compile(r"^#{1,6} (.+)$")
_SENTENCE_END = re.compile(r"(?<=[.;:!?])\s+")


def _split_block(block: str, max_chars: int) -> list[str]:
    """Split one over-long block at sentence ends, then hard-split what still overflows."""
    pieces: list[str] = []
    current = ""
    for sentence in _SENTENCE_END.split(block):
        while len(sentence) > max_chars:
            cut = sentence.rfind(" ", 0, max_chars)
            cut = cut if cut > 0 else max_chars
            if current:
                pieces.append(current)
                current = ""
            pieces.append(sentence[:cut].rstrip())
            sentence = sentence[cut:].lstrip()
        candidate = f"{current} {sentence}" if current else sentence
        if len(candidate) > max_chars and current:
            pieces.append(current)
            current = sentence
        else:
            current = candidate
    if current:
        pieces.append(current)
    return pieces


def sectionise(norm_text: str, max_chars: int = 4000, min_chars: int = 200) -> list[Section]:
    """Split on headings; split long sections at blank lines (then sentences); merge a
    fragment shorter than `min_chars` into the section after it (or before, if last)."""
    raw: list[tuple[str, list[str]]] = []
    for block in norm_text.split("\n\n") if norm_text else []:
        m = _HEADING_LINE.match(block.split("\n", 1)[0])
        if m or not raw:
            raw.append((m.group(1) if m else "", [block]))
        else:
            raw[-1][1].append(block)

    # A short fragment joins the section before it. Joining the one after it would make a
    # reordering look like an edit: the fragment would glue onto a different section.
    merged: list[tuple[str, list[str]]] = []
    for heading, blocks in raw:
        if merged and len("\n\n".join(blocks)) < min_chars:
            merged[-1] = (merged[-1][0], merged[-1][1] + blocks)
        else:
            merged.append((heading, blocks))

    sections: list[Section] = []
    for heading, blocks in merged:
        current: list[str] = []
        for block in blocks:
            for piece in [block] if len(block) <= max_chars else _split_block(block, max_chars):
                if current and len("\n\n".join([*current, piece])) > max_chars:
                    sections.append(Section(heading, "\n\n".join(current)))
                    current = []
                current.append(piece)
        if current:
            sections.append(Section(heading, "\n\n".join(current)))
    return sections
