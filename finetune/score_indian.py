"""Phase 5 scoring: every classifier on the hand-labelled Indian set, once.

Runs only when the first labeller has labelled all 300 paragraphs, and refuses to run
again once `runs/indian.json` exists. Each model uses its threshold chosen on OPP-115 dev.
Intervals resample policies; the gate against prompted gemma3:4b is Phase 7's
(`gate.gate`), now on Indian policies.

    python finetune/score_indian.py --labeller AS
"""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3

import numpy as np
from common import ROOT, RUNS, summary, to_sets
from gate import gate
from indian_sample import SAMPLE, TEXT
from label_indian import read_labels
from serve_eval import ADAPTER, HERE, decoder_classifier, encoder_classifier

from noticetrail import categorize
from noticetrail.llm import OllamaModel

OUT = RUNS / "indian.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labeller", required=True, help="the first labeller (gold standard)")
    args = ap.parse_args()
    if OUT.exists():
        raise SystemExit(f"{OUT.name} exists; the Indian set is scored once")
    with SAMPLE.open(newline="", encoding="utf-8") as f:
        sample = list(csv.DictReader(f))
    labels = read_labels(args.labeller)
    missing = [r["item"] for r in sample if int(r["item"]) not in labels]
    if missing:
        raise SystemExit(f"{len(missing)} paragraphs not labelled by {args.labeller} yet")
    texts_by_item = {
        int(d["item"]): d["text"] for d in map(json.loads, TEXT.read_text("utf-8").splitlines())
    }
    items = sorted(int(r["item"]) for r in sample)
    app_of = {int(r["item"]): r["app_id"] for r in sample}
    texts = [texts_by_item[i] for i in items]
    policy_of = [app_of[i] for i in items]
    gold = [labels[i] for i in items]

    bench = sqlite3.connect(ROOT / "data" / "bench.db")
    prompted = categorize.label_all(bench, OllamaModel("gemma3:4b"), texts)
    bench.close()
    if any(prompted[t] is None for t in texts):
        raise SystemExit("gemma3:4b failed on some paragraphs; rerun to retry them")
    baseline = [prompted[t] for t in texts]

    def threshold(run: str) -> float:
        return json.loads((RUNS / run).read_text())["chosen_on_dev"]["threshold"]

    models = {
        "ModernBERT-base (adopted)": (
            lambda: encoder_classifier(HERE / "models" / "ModernBERT-base"),
            threshold("encoder-ModernBERT-base-retrain.json"),
        ),
        "ModernBERT-base + teacher-labelled Indian paragraphs": (
            lambda: encoder_classifier(HERE / "models" / "ModernBERT-base-teacher"),
            threshold("encoder-ModernBERT-base-distil-teacher.json"),
        ),
        "ModernBERT-base + self-labelled Indian paragraphs": (
            lambda: encoder_classifier(HERE / "models" / "ModernBERT-base-self"),
            threshold("encoder-ModernBERT-base-distil-self.json"),
        ),
        "Qwen2.5-1.5B QLoRA": (decoder_classifier, threshold("qlora-Qwen2.5-1.5B.json")),
    }
    assert ADAPTER.exists()
    result = {
        "labeller": args.labeller,
        "paragraphs": len(items),
        "policies": len(set(policy_of)),
        "gemma3:4b, prompted": summary(policy_of, gold, baseline),
        "models": {},
    }
    for name, (load, t) in models.items():
        run = load()
        pred = to_sets(np.stack([run(x) for x in texts]), t)
        result["models"][name] = {
            "threshold": t,
            "test": summary(policy_of, gold, pred),
            "gate_vs_prompted": gate(policy_of, gold, baseline, pred),
        }
        print(name, result["models"][name]["test"]["macro_f1"], flush=True)
    OUT.write_text(json.dumps(result, indent=2))
    print(f"gemma3:4b {result['gemma3:4b, prompted']['macro_f1']}; wrote {OUT.name}")


if __name__ == "__main__":
    main()
