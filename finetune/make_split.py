"""Freeze the fine-tuning split. Run once, before any model is trained.

The 15 OPP-115 dev policies keep their role (prompt and threshold choices). The 100
policies that were the prompted baseline's test set are divided into 65 for training and
35 held out. Refuses to overwrite an existing split.

    python finetune/make_split.py
"""

from __future__ import annotations

import json
import random

from common import SPLITS, ZIP, segments

from noticetrail import opp115

SEED = 20261203  # chosen and written down before any training run
N_TRAIN = 65


def main() -> None:
    if SPLITS.exists():
        raise SystemExit(f"{SPLITS.name} exists; the split is frozen")
    policies = opp115.load(ZIP)
    dev, held = opp115.split(list(policies))
    ids = sorted(held)
    random.Random(SEED).shuffle(ids)
    train, test = sorted(ids[:N_TRAIN]), sorted(ids[N_TRAIN:])
    assert len(dev) == 15 and len(train) == 65 and len(test) == 35
    assert not (set(dev) | set(train)) & set(test) and not set(dev) & set(train)

    def support(ids: list[str]) -> dict[str, int]:
        segs = segments(policies, ids)
        return {c: sum(c in s.labels for s in segs) for c in opp115.CATEGORIES}

    out = {
        "seed": SEED,
        "rule": "opp115.split (seed 115) gives dev/held; held shuffled with seed, first 65 train",
        "policies": {"dev": dev, "train": train, "test": test},
        "segments": {
            k: len(segments(policies, v))
            for k, v in {"dev": dev, "train": train, "test": test}.items()
        },
        "test_support": support(test),
    }
    SPLITS.write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("segments", "test_support")}, indent=2))


if __name__ == "__main__":
    main()
