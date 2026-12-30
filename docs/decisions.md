# Design decisions

Short notes on choices that are not obvious from the code.

## Facts, not verdicts

Every field records something a reader can check against one quoted sentence: "the policy
names a contact person", not "the app complies with Rule 9". The notice rules do not apply
until 13 May 2027, a policy can say one thing and an app do another, and a legal reading is
not something a text extractor can be held to. A `false` value means no supporting text was
found, never that the app does not do the thing.

## The panel is fixed before anything is collected

The apps and the rule used to choose them are written down before the first fetch. Adding
apps later breaks the time series, and choosing them after seeing the data would let the
selection shape the result. Any later change to the panel is logged with its date, and
before/after comparisons use only the apps present at both times.

## A hand-written HTML extractor instead of trafilatura (2026-11-09)

trafilatura 2.3.1 drops short list items as boilerplate. Given a list of "Name", "Email",
"Phone", it returned only "Name" and "Phone", in every output format and with
`deduplicate=False` or `favor_precision=True`. A privacy policy's list of data items is
exactly the text this project measures, so silent loss there is not acceptable.

`noticetrail.parse.html_to_text` uses lxml instead. It never filters text by length. It
drops navigation, headers, footers, scripts and short cookie banners. It uses a single
`<main>`/`<article>` with at least 500 characters as the content, however big the menus
around it are: Axis Bank's mega-menu is about eight times the size of its policy. Two
failure modes found on real pages shaped it:

- ASP.NET pages wrap the whole page in one `<form>`, so forms are kept.
- libxml2 parses as HTML4 and can nest a whole page inside an unclosed `<header>` or
  `<nav>`. Any element holding more than half the content is therefore kept, even if it
  looks like chrome: some menu noise is better than losing the policy.

Hidden and `aria-hidden` elements are kept, because collapsed accordion panels hold
policy text.

## Blocked sites are not worked around (2026-11-09)

The collector identifies itself, honours robots.txt (RFC 9309: a 4xx means no rules, a 5xx
or unreachable robots.txt means do not fetch), and waits 10 s between requests to a host.
A site that answers 403 or drops the connection is recorded as blocked, and no
user-agent tricks are used. The browser fallback exists for pages that render with
JavaScript, not for getting past blocks; it keeps Chromium's user agent and appends the
Noticetrail identifier. For blocked apps the Internet Archive's copy is the source, and
the method is recorded per fetch.

## Redirects are followed one hop at a time (2026-11-17)

robots.txt binds per host, and a policy URL can redirect to another host (ten Indian
banks moved to *.bank.in in 2026). The collector follows each redirect itself, reads the
new host's robots.txt, and stops if it disallows Noticetrail, instead of letting the HTTP
client follow the chain unchecked. More than five hops is recorded as a network error.

## A failed model call is not an answer (2026-11-17)

A call that fails (Ollama down, timeout) is recorded but retried on the next run, and the
report refuses to run while any remain. Before this, a failure was cached and read as
"field absent", so a run with the model down would have published lower shares without
any error. A section refused as too long stays refused: that is a property of the text.

## Short fragments join the previous section (parser v3, 2026-11-09)

Sections shorter than 200 characters (a title block, a heading with one line) are merged
into the section before them, not after. Merging forward made a pure reordering of
sections look like an edit, because the title glued onto whichever section came next. A
fragment at the very start stays on its own.

## OPP-115 is used for evaluation only (2026-11-09)

The corpus manual licenses it for research, teaching and scholarship only, in the spirit
of CC BY-NC; the plan's "CC BY 4.0" was wrong. Its labels are never redistributed or
included in Noticetrail's dataset release.

## The category prompt was chosen on the dev split only (2026-11-10)

Four prompts were scored on the 15 dev policies (604 segments) with gemma3:4b. The first,
with one-line definitions, marked first-party collection on nearly every passage
(precision 0.45). The adopted one spells the definitions out and adds four rules; micro
F1 rose from 0.615 to 0.652 (paired bootstrap over policies, 95% interval +0.011 to
+0.060). Macro F1 rose from 0.605 to 0.634, but almost all of that is Do Not Track, which
has 5 segments, so the macro gain is not claimed. Adding worked examples made it worse.
The 100 test policies are scored once, with the final prompt and model.

## A new version is not a policy change (2026-11-16)

Pages fetched 14 minutes apart never changed version, but a week apart 14 of 101 did, and
12 of those were page chrome: stock tickers, playlists, banners, menus. The version hash
stays as it is (it records what the page said), and a separate screen,
`changes.policy_lines`, asks whether any changed line is a sentence about data practices
or carries an email address. On 20 hand-read archive/live pairs it missed 2 real edits of
10 and wrongly flagged 4 of 10, so reports call it a screen. Rejected: judging a line by
the section it sits in, because chrome lands at the end of the last policy section.

## Soft 404s are flagged, not trusted (2026-11-09)

A 200 response is not a policy. Paytm's guessed URL served the homepage. `noticetrail
status` marks a page as `policy` only when it has at least 1,500 characters and mentions
"privacy" or "personal data/information" at least five times; anything else is
`short_text` or `not_policy` and needs a look.

## A quote can be real and still prove nothing (2026-12-28)

The evidence check proves that a quote is in the policy, not that it supports the field.
The extractor took "Bangalore Water Supply and Sewerage Board" as the Data Protection
Board, and 7 of its 10 current apps with that field were wrong in this way. It also missed
the DPDP Act in three policies that name it. Four fields need a name to appear, so
`policy_fields` now asks for the name in the section, and naming the Act is decided by the
words alone. The rule runs when sections are rolled up, so nothing is extracted again.
Fields that need no name (retention, children, access) have no such check: their error
rates still wait for the hand labels. `before-vs-now.md` was made
before this fix and was wrong in its `board_complaint` and `mentions_dpdp` rows. It was made
again on 2026-12-30, against the live fetch of 26 December. Reading the quotes behind its
changes showed the same fault in the fields without a name check, so the report now says so
above its table.

## The database refuses, the model is only asked (2026-12-28)

SQL written by a model runs against an in-memory copy of three small tables, in a database
that holds nothing else. SQLite's authoriser allows plain reads of those three and a list
of harmless functions; limits on steps, length and expression depth stop runaway queries.
The SQL text is never inspected, because text can be disguised. The tests type hostile SQL
straight in, and each layer was removed once to see that a test fails without it.

## Current and old policies are separate tables (2026-12-28)

With one table and a `snapshot` column, gemma3:4b left the condition out in 6 of its 9
mistakes on the first 28 practice questions, and counted most apps twice. The prompt said
plainly to use it. Two tables make the mistake impossible to write.

## A section is found inside one policy, never across all of them (2026-12-28)

A question names an app nearly always. Keyword search over that app's own policy finds the
section in the first five for 91% of the practice questions, against 56% over every
policy at once. Five sections drawn at random from the app's policy would score 51%, so
the filter does most of the work and the ranking the rest.

## Keywords alone, not merged with vectors (2026-12-29)

The plan was to merge keyword and `nomic-embed-text` rankings. On the 45 practice
questions, inside the right app's policy, keywords put the section first for 56%, vectors
for 33% and the two merged for 40%. In the first five it is 91%, 80% and 91%. So answers
use keywords alone, which also saves a second model. Two cautions: 45 questions cannot
separate close methods, and the questions were written by someone looking at the section,
which favours shared words. `noticetrail exam search` still compares all three.
