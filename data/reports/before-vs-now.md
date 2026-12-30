# Privacy notices before the DPDP Rules and now

Apps with a readable policy in both snapshots: **64** (one app per shared policy; government apps excluded). Before: the Internet Archive copy closest to 1 Oct 2025 (1 Aug – 12 Nov 2025). After: the latest live fetch.

Policy text identical after normalisation: **8/64 (12%, 6%–23%)**. A difference can also come from fetching (archive copy vs live page, plain request vs browser), so a changed text is a candidate change, not a confirmed one.

Changed in sentences about data practices: **46/64 (72%, 60%–81%)**. The rest of the differences are page chrome (menus, banners, tickers) or cosmetic. This filter misses edits with no data word in the changed line and can count a footer that carries an email address; treat it as a screen, not a count of edits.

These are facts about what the policy texts say, extracted by a local model (`gemma3:4b`, fingerprint `7d43562156643d9f`) and backed by verified quotes. They are not statements about compliance; the notice rules apply from 13 May 2027.

**A quote can be real and still not support its field.** The model has taken "These Terms are governed by the laws of India" as data sent abroad. So *Added* and *Dropped* point to passages worth reading; they are not findings. Only `mentions_dpdp` is decided by the words themselves.

| Field | Before | After | Added | Dropped | p (exact McNemar) | q (BH) |
|---|---|---|---|---|---|---|
| `mentions_dpdp` | 5/64 (8%, 3%–17%) | 7/64 (11%, 5%–21%) | 3 | 1 | 0.625 | 1 |
| `right_access` | 27/64 (42%, 31%–54%) | 33/64 (52%, 40%–63%) | 6 | 0 | 0.0312 | 0.438 |
| `right_correction_erasure` | 50/64 (78%, 67%–86%) | 49/64 (77%, 65%–85%) | 3 | 4 | 1 | 1 |
| `right_nomination` | 3/64 (5%, 2%–13%) | 3/64 (5%, 2%–13%) | 1 | 1 | 1 | 1 |
| `board_complaint` | 1/64 (2%, 0%–8%) | 1/64 (2%, 0%–8%) | 0 | 0 | 1 | 1 |
| `contact_person` | 51/64 (80%, 68%–88%) | 49/64 (77%, 65%–85%) | 4 | 6 | 0.754 | 1 |
| `grievance_officer` | 38/64 (59%, 47%–71%) | 37/64 (58%, 46%–69%) | 2 | 3 | 1 | 1 |
| `grievance_days` | 11/64 (17%, 10%–28%) | 10/64 (16%, 9%–26%) | 0 | 1 | 1 | 1 |
| `retention_stated` | 54/64 (84%, 74%–91%) | 55/64 (86%, 75%–92%) | 1 | 0 | 1 | 1 |
| `children` | 31/64 (48%, 37%–60%) | 31/64 (48%, 37%–60%) | 2 | 2 | 1 | 1 |
| `cross_border` | 28/64 (44%, 32%–56%) | 32/64 (50%, 38%–62%) | 6 | 2 | 0.289 | 1 |
| `consent_manager` | 1/64 (2%, 0%–8%) | 1/64 (2%, 0%–8%) | 0 | 0 | 1 | 1 |
| `withdraw_consent` | 44/64 (69%, 57%–79%) | 48/64 (75%, 63%–84%) | 5 | 1 | 0.219 | 1 |
| `last_updated` | 28/64 (44%, 32%–56%) | 31/64 (48%, 37%–60%) | 4 | 1 | 0.375 | 1 |

## Coverage

- live policy: 98
- live http_error: 27
- live robots_unreachable: 12
- live robots_disallowed: 5
- live short_text: 3
- live not_policy: 3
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
