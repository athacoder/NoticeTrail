"""Phase 7: Tripwire's non-inferiority gate, fine-tuned classifiers against prompted gemma3:4b.

Rule, fixed before this script was first run (5 December 2026):

- Baseline: gemma3:4b, prompted, from its cached labels. Candidate to adopt: ModernBERT-base
  as ONNX fp32 on the CPU, picked on cost (no GPU, 43 ms per section). The Qwen2.5-1.5B
  adapter is gated too, for the record.
- Metric: macro F1 on the 35 test policies. Each bootstrap draw resamples policies and
  scores both models on the same draw (paired), 10,000 draws.
- Tripwire's verdict on the two-sided 90% interval of the difference (alpha 0.05 per
  side) with a margin of 0.03: IMPROVED, PASS, REGRESSED or INCONCLUSIVE.
- Slices: each category's F1 difference, paired the same way, p-values adjusted with
  Tripwire's Benjamini-Hochberg. A category that is significantly worse blocks adoption.
- Adopt only on IMPROVED or PASS with no blocking category.

The Indian test set (Phase 5) does not exist yet, so this gate covers OPP-115 only.

    python finetune/gate.py
"""

from __future__ import annotations

import json
import sqlite3

import numpy as np
from common import CATEGORIES, ROOT, RUNS, ZIP, _counts, load_splits, macro_f1, segments, to_sets
from serve_eval import ENCODER, ONNX_DIR, decoder_classifier, onnx_classifier
from transformers import AutoTokenizer
from tripwire.stats import adjust, verdict

from noticetrail import opp115
from noticetrail.categorize import text_hash

MARGIN = 0.03
ALPHA = 0.05
N_BOOT = 10_000
SEED = 0


def f1(totals: np.ndarray) -> np.ndarray:
    """Per-category F1 from summed (tp, fp, fn), on the last two axes (category, 3)."""
    tp, fp, fn = totals[..., 0], totals[..., 1], totals[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)


def gate(policy_of: list[str], gold: list, base: list, head: list) -> dict:
    ids = sorted(set(policy_of))

    def per_policy(pred: list) -> np.ndarray:
        counts = _counts(gold, pred)
        return np.stack(
            [counts[[i for i, p in enumerate(policy_of) if p == pid]].sum(axis=0) for pid in ids]
        )

    b, h = per_policy(base), per_policy(head)
    draws = np.random.default_rng(SEED).integers(0, len(ids), size=(N_BOOT, len(ids)))
    cat_diff = f1(h[draws].sum(axis=1)) - f1(b[draws].sum(axis=1))  # (draws, categories)
    macro_diff = cat_diff.mean(axis=1)
    point_cat = f1(h.sum(axis=0)) - f1(b.sum(axis=0))
    lo, hi = np.percentile(macro_diff, [100 * ALPHA, 100 * (1 - ALPHA)])

    # Two-sided bootstrap p-value per category: how often the draw crosses zero.
    p = [
        float(min(1.0, 2 * min((cat_diff[:, j] <= 0).mean(), (cat_diff[:, j] >= 0).mean())))
        for j in range(len(CATEGORIES))
    ]
    p_adj = adjust(p)
    slices = {
        c: {"delta": round(float(point_cat[j]), 4), "p_adjusted": round(p_adj[j], 4)}
        for j, c in enumerate(CATEGORIES)
    }
    blocking = [c for j, c in enumerate(CATEGORIES) if point_cat[j] < 0 and p_adj[j] < ALPHA]
    v = verdict(float(lo), float(hi), MARGIN)
    return {
        "delta_macro_f1": round(float(point_cat.mean()), 4),
        "interval_90": [round(float(lo), 4), round(float(hi), 4)],
        "verdict": v,
        "blocking_categories": blocking,
        "adopt": v in ("IMPROVED", "PASS") and not blocking,
        "categories": slices,
    }


def main() -> None:
    test = segments(opp115.load(ZIP), load_splits()["test"])
    texts = [s.text for s in test]
    policy_of, gold = [s.policy for s in test], [s.labels for s in test]

    fingerprint = json.loads(
        (ROOT / "data" / "metrics" / "opp115-test-gemma3_4b.json").read_text()
    )["fingerprint"]
    conn = sqlite3.connect(ROOT / "data" / "bench.db")
    cache = {
        h: frozenset(json.loads(lab))
        for h, lab in conn.execute(
            "SELECT text_hash, labels FROM category_label "
            "WHERE fingerprint = ? AND labels IS NOT NULL",
            (fingerprint,),
        )
    }
    baseline = [cache[text_hash(t)] for t in texts]

    serve = {r["method"]: r for r in json.loads((RUNS / "serve.json").read_text())["runs"]}
    candidates = {
        "ModernBERT-base, ONNX fp32, CPU": lambda: onnx_classifier(
            ONNX_DIR / "model.onnx", AutoTokenizer.from_pretrained(ENCODER)
        ),
        "Qwen2.5-1.5B QLoRA, NF4 + adapter, GPU": decoder_classifier,
    }
    result = {
        "rule": {"margin": MARGIN, "alpha": ALPHA, "bootstrap": N_BOOT, "unit": "policy"},
        "gates": {},
    }
    for name, load in candidates.items():
        run = load()
        pred = to_sets(np.stack([run(t) for t in texts]), serve[name]["threshold"])
        # The same predictions as the Phase 6 run, or the gate is not gating what was measured.
        assert abs(macro_f1(gold, pred) - serve[name]["test"]["macro_f1"]) < 1e-3, name
        result["gates"][name] = gate(policy_of, gold, baseline, pred)
        print(
            name,
            json.dumps({k: v for k, v in result["gates"][name].items() if k != "categories"}),
            flush=True,
        )
    (RUNS / "gate.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
