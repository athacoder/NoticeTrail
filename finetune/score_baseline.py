"""Score the prompted baseline on the frozen split, from its cached labels only.

Reads the labels gemma3:4b gave in the original OPP-115 test run (bench.db, keyed by the
fingerprint recorded in data/metrics), so no model is called. First re-derives the
published 100-policy score as a check, then scores the 35 test policies.

    python finetune/score_baseline.py
"""

from __future__ import annotations

import json
import sqlite3

from common import RUNS, ROOT, ZIP, load_splits, macro_f1, per_category_f1, policy_bootstrap, segments

from noticetrail import opp115
from noticetrail.categorize import text_hash

METRICS = ROOT / "data" / "metrics" / "opp115-test-gemma3_4b.json"
BENCH = ROOT / "data" / "bench.db"


def main() -> None:
    recorded = json.loads(METRICS.read_text())
    conn = sqlite3.connect(BENCH)
    cache = {
        h: frozenset(json.loads(lab))
        for h, lab in conn.execute(
            "SELECT text_hash, labels FROM category_label WHERE fingerprint = ? AND labels IS NOT NULL",
            (recorded["fingerprint"],),
        )
    }
    policies = opp115.load(ZIP)
    splits = load_splits()

    def evaluate(ids: list[str]) -> dict:
        segs = segments(policies, ids)
        missing = [s for s in segs if text_hash(s.text) not in cache]
        if missing:
            raise SystemExit(f"{len(missing)} segments have no cached label; refusing to call the model")
        gold = [s.labels for s in segs]
        pred = [cache[text_hash(s.text)] for s in segs]
        policy_of = [s.policy for s in segs]
        lo, hi = policy_bootstrap(policy_of, gold, pred)
        keep = [c for c in opp115.CATEGORIES if c != "Do Not Track"]
        per = per_category_f1(gold, pred)
        return {
            "policies": len(ids),
            "segments": len(segs),
            "macro_f1": round(macro_f1(gold, pred), 4),
            "ci95": [round(lo, 4), round(hi, 4)],
            "macro_f1_without_do_not_track": round(sum(per[c] for c in keep) / len(keep), 4),
            "per_category_f1": {c: round(v, 4) for c, v in per.items()},
        }

    full = evaluate(splits["train"] + splits["test"])
    if abs(full["macro_f1"] - recorded["macro_f1"]) > 1e-4:
        raise SystemExit(f"re-derived {full['macro_f1']} != recorded {recorded['macro_f1']:.4f}")
    result = {
        "method": "gemma3:4b zero-shot (cached)",
        "fingerprint": recorded["fingerprint"],
        "check_100_policies": {k: full[k] for k in ("segments", "macro_f1", "ci95")},
        "test": evaluate(splits["test"]),
    }
    RUNS.mkdir(exist_ok=True)
    (RUNS / "baseline-gemma3_4b.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
