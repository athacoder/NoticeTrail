# Labelling codebook (draft)

How to label one privacy policy for the Group B fields. A label is a fact about the
**text of the policy version shown**, never about what the company does.

Draft status: freeze this file (date it below) before labelling the 30 test policies.
Change it only while labelling the 10 dev policies.

## General rules

1. Answer `y` only if a sentence in the policy itself states the fact as defined. Paste
   that one sentence exactly; `noticetrail label next` rejects a quote that is not in the
   text.
2. Answer `n` when nothing states it. `n` means "no supporting text found", not "the app
   does not do this".
3. A definition is not a statement. "'Child' means a person under 18" alone is `n` for
   `children`; "We do not knowingly collect data from persons under 18" is `y`.
4. A link to another document ("see our Cookie Policy") does not count. Only the text of
   this policy does.
5. When unsure, write the case in the log at the bottom, decide, and apply the same
   decision every time after.

## Fields

| Field | `y` when the policy... | Common traps (`n`) |
|---|---|---|
| `mentions_dpdp` | names the Digital Personal Data Protection Act, 2023 or the DPDP Rules, 2025 | the IT Act 2000 or SPDI Rules 2011 alone |
| `right_access` | says users can obtain a summary or copy of their data, or information about its processing | sentences that only say what the company collects or uses |
| `right_correction_erasure` | says users can correct, complete, update or erase their data, or ask for it | "you can update your profile" counts; "we update this policy" does not |
| `right_nomination` | says users can nominate someone to exercise their rights on death or incapacity | nominees for bank accounts or insurance |
| `board_complaint` | says users can complain to the Data Protection Board of India, by name | complaints to the company or its grievance officer |
| `contact_person` | names a DPO or another person/office with contact details for questions about personal data | a general customer-care number; a grievance officer, unless the policy says they also take privacy questions |
| `grievance_officer` | names a grievance officer by name or title | "contact us" with no officer |
| `grievance_days` | states a number of days to respond to or resolve a grievance | "promptly", "as soon as possible" |
| `retention_stated` | says how long data is kept, or the rule that decides it ("until the purpose is served", "as required by law") | cookie lifetimes; lists of purposes |
| `children` | sets a rule about children or minors (age limit, parental consent) | a bare definition of "child" |
| `cross_border` | says data may be transferred to, stored in or processed in a country outside India | "data is stored in India"; which courts have jurisdiction |
| `consent_manager` | mentions a Consent Manager as defined in the DPDP Act | "manage your consent in settings" |
| `withdraw_consent` | says how users can withdraw consent | opting out of marketing only counts if the policy frames it as withdrawing consent |
| `last_updated` | states the date the policy was last updated or took effect | dates of other documents |

## Decision log

- 2026-11-09: rules 3 and 4 and the traps column come from errors seen in the first trial
  extraction (Paytm, PhonePe, CRED).
