# The panel

`apps.csv` is the fixed list of apps Noticetrail follows. It is written down before the
analysis so that nobody, including me, can pick apps to suit a story.

## Selection rule (draft, 2026-11-09)

- Twelve sectors with twelve apps each, plus four government apps analysed separately
  (the DPDP Act treats the State differently).
- An app qualifies if it is a consumer app run by a company headquartered in India and
  offers an English privacy policy on the web.
- Within a sector, the apps are large, well-known consumer apps chosen by name. They were
  **not** read off Google Play's charts: Play's terms restrict automated access, and the
  hand reading the plan called for has not been done yet.

Status: **draft, not frozen.** Before freezing, check each sector against Google Play's
top charts by hand, record the date, and swap apps only with a dated note below. After the
freeze, no app is added or removed; a broken URL is fixed, not replaced.

## Columns

| Column | Meaning |
|---|---|
| `app_id` | Stable id, lowercase letters, digits and `-` |
| `name`, `company` | App name and the operating company |
| `sector` | One of the sectors in `noticetrail.registry.SECTORS` |
| `policy_url` | The English privacy policy the app links to |
| `url_source` | Where the URL came from: `draft` (my first guess) or `homepage link <date>` (found on the company's own homepage) |
| `policy_group` | Apps sharing one policy have the same group; analyses count a group once |
| `added_on` | Date the row was added |
| `notes` | Anything unusual |

## Change log

- 2026-11-09: first draft, 148 apps. First live collection: 89 fetched, 59 failed
  (wrong guessed URLs, bot blocks, robots.txt). 21 URLs corrected from each company's own
  homepage link; PNB's site has moved to `pnb.bank.in`.
