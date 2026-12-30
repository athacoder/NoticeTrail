# Noticetrail

India's Digital Personal Data Protection Rules, 2025 change what an app's privacy notice has
to say, and most of those duties apply from 13 May 2027. Noticetrail keeps a weekly,
versioned copy of the privacy policies of a fixed panel of Indian apps and records what each
one says, field by field, with the sentence it came from.

It records what policies say. It does not judge whether an app complies with the law.

**Status:** early development. Collection, parsing, extraction and the before/after
comparison run locally; the extractor's accuracy is not measured yet, so no number from it
is published.

## How it works

1. `collect` fetches each app's policy (robots.txt honoured, 10 s between requests to a
   host, an identifying user agent) and stores the raw bytes under their SHA-256.
   Pages that render with JavaScript are fetched again in headless Chromium.
   `collect --wayback` takes the Internet Archive capture closest to 1 October 2025,
   before the Rules were notified.
2. `parse` turns pages into normalised text, a version hash that ignores volatile lines
   ("Last updated…"), and sections.
3. `extract` asks a local model (Ollama) for 14 observable fields per section. Every
   positive value must quote a sentence that a program then finds in the section; a quote
   that is not there does not count. Results are cached by section hash.
4. `compare` sets the pre-Rules copies against the live ones on the same apps: shares with
   Wilson intervals, exact McNemar tests on the apps that added or dropped a field, and
   Benjamini–Hochberg across fields. Once the extractor's error rates are measured on
   hand-labelled policies, shares are also corrected for them (Rogan–Gladen, bootstrap).
5. `bench-opp115` scores the section classifier against OPP-115's expert labels;
   `label` collects human labels for the DPDP fields and scores the extractor on them.

## Asking questions

```bash
noticetrail ask "How do I take back my consent on Goibibo?"
noticetrail ask "Does cult.fit use AI?" --as-of 2025-12-31
noticetrail ask "Which apps added a right to nominate since the Rules?"
```

- A question that names one app is answered from that app's policy, as it stood on the
  date asked about. Search picks five sections, a local model answers from one sentence,
  a program checks that the sentence is really there, and the model is asked once more
  whether the sentence is enough. If any of that fails, the answer is a refusal.
- A question about many apps becomes one SQL query over three small tables of facts. The
  answer comes with the SQL. The database, not the model, enforces what may run: reads of
  those tables and nothing else, within limits on time and size. The tests type hostile
  SQL straight in, with no model in between.
- `noticetrail serve` offers both as read-only tools to an assistant, over the Model
  Context Protocol (`pip install -e ".[mcp]"`).

What this cannot do: a checked quote proves that the words are in the policy, not that the
answer reads them rightly. Counts rest on facts a small model read out, and those have no
measured accuracy yet. The questions in `data/ask/` were drafted by a model; each answer's
quote was checked against the policy by a program, and no person has reviewed them yet.
`noticetrail exam` scores search and answers on them.

## Measured so far

- Section classifier (OPP-115's ten categories, gemma3:4b zero-shot, run locally):
  macro F1 0.657 (95% interval 0.637–0.679, bootstrap over policies) on 100 held-out
  policies, scored once after the prompt was chosen on 15 separate ones. Published
  OPP-115 results use trained models and other setups, so this is not a like-for-like
  comparison.
- Fine-tuned on 65 OPP-115 policies, a 149M-parameter encoder (ModernBERT-base, ONNX on
  the CPU) reaches macro F1 0.782 on 35 held-out policies against 0.663 for the prompted
  model on the same policies, at 43 ms per section instead of 1.8 s. Tripwire's gate calls
  it IMPROVED (+0.119, 90% interval +0.090 to +0.149). TF-IDF, ModernBERT and QLoRA
  Qwen2.5 1.5B/3B are compared in [finetune/](finetune/README.md).
- The DPDP fields have no measured accuracy yet: that needs the hand labels.

## Install

```bash
pip install -e ".[dev,browser]"
python -m playwright install chromium
noticetrail --help
```

Requires Python 3.12 or newer, and [Ollama](https://ollama.com) with `gemma3:4b` for
extraction and `qwen3:4b` for answers (`nomic-embed-text` only for `exam search`). Tests use
a mock model and recorded responses; they never touch the network.

## Data

Raw policy texts stay local: they are the companies' copyrighted text. The panel
(`data/registry/apps.csv`) and its selection rule are in the repository. OPP-115 is used
for evaluation under its research licence and is not redistributed.

## Licence

Code under the [MIT licence](LICENSE).
