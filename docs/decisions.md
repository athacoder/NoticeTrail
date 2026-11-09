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
