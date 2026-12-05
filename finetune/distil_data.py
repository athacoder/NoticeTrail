"""Phase 4 data: Indian paragraphs for distillation, labelled by the qwen2.5:7b teacher.

Paragraphs (same rule as the Indian test set) come from live-snapshot policies outside the
test set: the 30 sampled apps, every app sharing a policy group with them, and any
paragraph whose text also appears in the test set are excluded. At most 20 paragraphs per
policy, 2,000 in all, seeded. The teacher uses Noticetrail's prompted classifier, cached in
data/bench.db; the text stays local (`indian/distil.jsonl`, git-ignored).

    python finetune/distil_data.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import sqlite3

from indian_sample import OUT, ROOT, SAMPLE, paragraphs

from noticetrail import categorize, registry
from noticetrail.db import connect
from noticetrail.llm import OllamaModel
from noticetrail.pipeline import snapshot

DISTIL = OUT / "distil.jsonl"
TEACHER = "qwen2.5:7b"
SEED = 20261206
N, PER_POLICY = 2000, 20


def main() -> None:
    apps = registry.load(ROOT / "data" / "registry" / "apps.csv")
    with SAMPLE.open(newline="", encoding="utf-8") as f:
        test_rows = list(csv.DictReader(f))
    test_apps = {r["app_id"] for r in test_rows}
    test_groups = {a.policy_group for a in apps if a.app_id in test_apps}
    test_hashes = {r["text_hash"] for r in test_rows}

    conn = connect(ROOT / "data" / "noticetrail.db")
    versions = snapshot(conn, [a.app_id for a in apps if a.policy_group not in test_groups], "live")
    rng = random.Random(SEED)
    pool: list[dict] = []
    for app_id, vh in sorted(versions.items()):
        units = [
            p
            for (text,) in conn.execute(
                "SELECT text FROM section WHERE version_hash = ? ORDER BY ord", (vh,)
            )
            for p in paragraphs(text)
            if hashlib.sha256(p.encode()).hexdigest()[:16] not in test_hashes
        ]
        units = list(dict.fromkeys(units))  # a policy can repeat a paragraph
        pool += [
            {"app_id": app_id, "text": p} for p in rng.sample(units, min(PER_POLICY, len(units)))
        ]
    conn.close()
    # Shared policies (one text, several apps) would otherwise appear more than once.
    pool = list({d["text"]: d for d in pool}.values())
    chosen = rng.sample(pool, min(N, len(pool)))

    bench = sqlite3.connect(ROOT / "data" / "bench.db")
    model = OllamaModel(TEACHER)

    def show(i: int, n: int) -> None:
        if i % 100 == 0 or i == n:
            print(f"  {i}/{n} labelled", flush=True)

    labels = categorize.label_all(bench, model, [d["text"] for d in chosen], progress=show)
    bench.close()
    failed = sum(labels[d["text"]] is None for d in chosen)
    with DISTIL.open("w", encoding="utf-8") as f:
        for d in chosen:
            lab = labels[d["text"]]
            if lab is not None:
                f.write(json.dumps(d | {"teacher": sorted(lab)}, ensure_ascii=False) + "\n")
    print(
        f"{len(chosen)} paragraphs from {len({d['app_id'] for d in chosen})} policies, "
        f"{failed} teacher failures -> {DISTIL.relative_to(ROOT)}"
    )


if __name__ == "__main__":
    main()
