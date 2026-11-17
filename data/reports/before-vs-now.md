# Privacy notices before the DPDP Rules and now

Apps with a readable policy in both snapshots: **65** (one app per shared policy; government apps excluded). Before: the Internet Archive copy closest to 1 Oct 2025 (1 Aug – 12 Nov 2025). After: the latest live fetch.

Policy text identical after normalisation: **11/65 (17%, 10%–28%)**. A difference can also come from fetching (archive copy vs live page, plain request vs browser), so a changed text is a candidate change, not a confirmed one.

Changed in sentences about data practices: **44/65 (68%, 56%–78%)**. The rest of the differences are page chrome (menus, banners, tickers) or cosmetic. This filter misses edits with no data word in the changed line and can count a footer that carries an email address; treat it as a screen, not a count of edits.

These are facts about what the policy texts say, extracted by a local model (`gemma3:4b`, fingerprint `7d43562156643d9f`) and backed by verified quotes. They are not statements about compliance; the notice rules apply from 13 May 2027.

| Field | Before | After | Added | Dropped | p (exact McNemar) | q (BH) |
|---|---|---|---|---|---|---|
| `mentions_dpdp` | 3/65 (5%, 2%–13%) | 2/65 (3%, 1%–11%) | 0 | 1 | 1 | 1 |
| `right_access` | 27/65 (42%, 30%–54%) | 31/65 (48%, 36%–60%) | 4 | 0 | 0.125 | 0.875 |
| `right_correction_erasure` | 49/65 (75%, 64%–84%) | 49/65 (75%, 64%–84%) | 3 | 3 | 1 | 1 |
| `right_nomination` | 3/65 (5%, 2%–13%) | 3/65 (5%, 2%–13%) | 1 | 1 | 1 | 1 |
| `board_complaint` | 4/65 (6%, 2%–15%) | 5/65 (8%, 3%–17%) | 1 | 0 | 1 | 1 |
| `contact_person` | 52/65 (80%, 69%–88%) | 52/65 (80%, 69%–88%) | 5 | 5 | 1 | 1 |
| `grievance_officer` | 40/65 (62%, 49%–72%) | 39/65 (60%, 48%–71%) | 3 | 4 | 1 | 1 |
| `grievance_days` | 12/65 (18%, 11%–30%) | 12/65 (18%, 11%–30%) | 1 | 1 | 1 | 1 |
| `retention_stated` | 54/65 (83%, 72%–90%) | 56/65 (86%, 76%–93%) | 2 | 0 | 0.5 | 1 |
| `children` | 32/65 (49%, 37%–61%) | 31/65 (48%, 36%–60%) | 1 | 2 | 1 | 1 |
| `cross_border` | 30/65 (46%, 35%–58%) | 31/65 (48%, 36%–60%) | 4 | 3 | 1 | 1 |
| `consent_manager` | 1/65 (2%, 0%–8%) | 1/65 (2%, 0%–8%) | 0 | 0 | 1 | 1 |
| `withdraw_consent` | 45/65 (69%, 57%–79%) | 48/65 (74%, 62%–83%) | 4 | 1 | 0.375 | 1 |
| `last_updated` | 30/65 (46%, 35%–58%) | 34/65 (52%, 40%–64%) | 4 | 0 | 0.125 | 0.875 |

## Coverage

- live policy: 100
- live http_error: 24
- live robots_unreachable: 11
- live robots_disallowed: 5
- live short_text: 4
- live not_policy: 3
- live network_error: 1
- archive policy: 77
- archive no_capture: 44
- archive short_text: 16
- archive network_error: 9
- archive not_policy: 2

## How to read this

- Shares carry 95% Wilson intervals. With this many apps, differences of a few points are within noise.
- *Added* and *Dropped* count apps whose policy gained or lost the field between the two snapshots. The p-value tests whether additions and drops are equally likely; q adjusts for testing all fields at once.
- The extractor makes mistakes. Until its error rates are measured on hand-labelled policies, the shares above are raw. With measured rates, a corrected share is shown where sensitivity + specificity >= 1.5.
- The before snapshot comes from the Internet Archive, the after snapshot from the live sites; apps blocked live or missing from the Archive drop out.
