"""Phase 5: draw the Indian test set for the section classifiers. Run once.

30 policies from the live snapshot, picked like the extractor's label sample (one app per
policy group, sectors round-robin, no government apps), and 10 paragraphs from each.
Drawn before any model has labelled these paragraphs; refuses to overwrite.

The unit is a paragraph, not a Noticetrail section: sections are cut for extraction
(median 1,359 characters, up to 4,000) and would exceed the classifiers' 512-token input,
while OPP-115 segments are paragraphs (median 377). Blocks shorter than 200 characters join
the next one, so a heading or a one-line lead-in travels with its text, and blocks over
1,500 characters split at sentence ends. Over every live section that gives a median of
331 characters and a 90th percentile of 715 (OPP-115: 377 and 831).

Two paragraphs per policy (60) are marked for a second labeller, for Cohen's kappa.

`indian/sample.csv` holds ids only and is committed; the paragraph text is the companies'
copyrighted text and stays in `indian/text.jsonl` (git-ignored).

    python finetune/indian_sample.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
from pathlib import Path

from noticetrail import registry
from noticetrail.db import connect
from noticetrail.labels import draw_sample
from noticetrail.parse import _split_block
from noticetrail.pipeline import snapshot

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "indian"
SAMPLE = OUT / "sample.csv"
TEXT = OUT / "text.jsonl"
SEED = 20261205  # written down before the draw
N_POLICIES, PER_POLICY, PER_POLICY_DOUBLE = 30, 10, 2
MIN_CHARS, MAX_CHARS = 200, 1500


def paragraphs(section_text: str) -> list[str]:
    out: list[str] = []
    lead = ""
    for block in section_text.split("\n\n"):
        current = f"{lead}\n\n{block}" if lead else block
        if len(current) < MIN_CHARS:
            lead = current
            continue
        out.append(current)
        lead = ""
    if lead:
        if out:
            out[-1] = f"{out[-1]}\n\n{lead}"
        else:
            out.append(lead)
    return [q for p in out for q in ([p] if len(p) <= MAX_CHARS else _split_block(p, MAX_CHARS))]


def main() -> None:
    if SAMPLE.exists():
        raise SystemExit(f"{SAMPLE.name} exists; the sample is fixed once drawn")
    apps = registry.load(ROOT / "data" / "registry" / "apps.csv")
    problems = registry.validate(apps)
    if problems:
        raise SystemExit("\n".join(problems))
    conn = connect(ROOT / "data" / "noticetrail.db")
    versions = snapshot(conn, [a.app_id for a in apps], "live")
    picked = [a for a, _ in draw_sample(apps, set(versions), n_dev=0, n_test=N_POLICIES, seed=SEED)]
    sector = {a.app_id: a.sector for a in apps}
    rng = random.Random(SEED)

    rows, texts = [], []
    for app_id in picked:
        vh = versions[app_id]
        units = [
            (ord_, i, p)
            for ord_, text in conn.execute(
                "SELECT ord, text FROM section WHERE version_hash = ? ORDER BY ord", (vh,)
            )
            for i, p in enumerate(paragraphs(text))
        ]
        chosen = sorted(rng.sample(units, min(PER_POLICY, len(units))))
        double = set(rng.sample(range(len(chosen)), min(PER_POLICY_DOUBLE, len(chosen))))
        for k, (ord_, i, p) in enumerate(chosen):
            item = len(rows) + 1
            digest = hashlib.sha256(p.encode()).hexdigest()[:16]
            rows.append([item, app_id, sector[app_id], vh, ord_, i, digest, int(k in double)])
            texts.append({"item": item, "text": p})
    conn.close()

    # Labelling order is shuffled so neighbouring paragraphs of one policy do not prime
    # each other; item numbers stay as drawn.
    order = list(range(len(rows)))
    rng.shuffle(order)
    OUT.mkdir(exist_ok=True)
    with SAMPLE.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item", "app_id", "sector", "version_hash", "section_ord", "paragraph",
                    "text_hash", "double", "order"])  # fmt: skip
        for pos, j in enumerate(order):
            w.writerow([*rows[j], pos + 1])
    with TEXT.open("w", encoding="utf-8") as f:
        for t in texts:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    print(
        f"{len(rows)} paragraphs from {len(picked)} policies "
        f"({sum(r[7] for r in rows)} double-labelled) -> {SAMPLE.relative_to(ROOT)}"
    )


if __name__ == "__main__":
    main()
