"""Method 2: a small encoder (ModernBERT-base, Apache 2.0), fully fine-tuned.

Trains on the 65 train policies. The epoch and one global threshold are chosen on the 15
dev policies; the 35 test policies are scored once, with the chosen epoch's weights.

    python finetune/encoder.py
    python finetune/encoder.py --save finetune/models/ModernBERT-base   # retrain and keep weights

Phase 4 adds Indian paragraphs (`distil_data.py`) to the training set, labelled either by
the qwen2.5:7b teacher or by the retrained encoder itself (self-training, at its dev
threshold). The epoch and threshold are still chosen on OPP-115 dev: there is no Indian dev.

    python finetune/encoder.py --distil teacher --save finetune/models/ModernBERT-base-teacher
    python finetune/encoder.py --distil self --save finetune/models/ModernBERT-base-self
"""

from __future__ import annotations

import os

os.environ.setdefault("USE_HUB_KERNELS", "NO")  # Hub kernels need Triton: no native Windows build

import argparse
import copy
import json
import random
import time

import numpy as np
import torch
from common import CATEGORIES, RUNS, ZIP, best_threshold, load_splits, segments, summary, to_sets
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from noticetrail import opp115

MODEL = "answerdotai/ModernBERT-base"
SEED = 0
EPOCHS = 5
BATCH = 8
ACCUM = 2
LR = 5e-5
MAX_LEN = 512


def distil_segments(source: str) -> list[opp115.Segment]:
    from distil_data import DISTIL
    from serve_eval import ENCODER, ONNX_DIR, onnx_classifier

    rows = [json.loads(line) for line in DISTIL.read_text(encoding="utf-8").splitlines()]
    if source == "teacher":
        labels = [frozenset(d["teacher"]) for d in rows]
    else:
        retrain = json.loads((RUNS / "encoder-ModernBERT-base-retrain.json").read_text())
        run = onnx_classifier(ONNX_DIR / "model.onnx", AutoTokenizer.from_pretrained(ENCODER))
        labels = to_sets(
            np.stack([run(d["text"]) for d in rows]), retrain["chosen_on_dev"]["threshold"]
        )
    return [
        opp115.Segment(d["app_id"], i, d["text"], lab)
        for i, (d, lab) in enumerate(zip(rows, labels, strict=True))
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--save", help="directory for the chosen epoch's weights (marks the run as a retrain)"
    )
    ap.add_argument("--distil", choices=("teacher", "self"), help="add labelled Indian paragraphs")
    args = ap.parse_args()
    random.seed(SEED)
    torch.manual_seed(SEED)
    policies = opp115.load(ZIP)
    splits = load_splits()
    train, dev, test = (segments(policies, splits[k]) for k in ("train", "dev", "test"))
    extra = distil_segments(args.distil) if args.distil else []
    train += extra
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, num_labels=len(CATEGORIES), problem_type="multi_label_classification"
    ).to("cuda")

    def batches(segs: list[opp115.Segment], shuffle: bool):
        order = list(range(len(segs)))
        if shuffle:
            random.shuffle(order)
        for i in range(0, len(order), BATCH):
            part = [segs[j] for j in order[i : i + BATCH]]
            enc = tok(
                [s.text for s in part],
                truncation=True,
                max_length=MAX_LEN,
                padding=True,
                return_tensors="pt",
            ).to("cuda")
            y = torch.tensor(
                [[float(c in s.labels) for c in CATEGORIES] for s in part], device="cuda"
            )
            yield enc, y

    @torch.no_grad()
    def predict(segs: list[opp115.Segment]) -> np.ndarray:
        model.eval()
        out = []
        for enc, _ in batches(segs, shuffle=False):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out.append(torch.sigmoid(model(**enc).logits.float()).cpu().numpy())
        return np.concatenate(out)

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = EPOCHS * -(-len(train) // (BATCH * ACCUM))
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    dev_gold = [s.labels for s in dev]
    history, best, best_state = [], None, None
    torch.cuda.reset_peak_memory_stats()
    start = time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        losses = []
        for i, (enc, y) in enumerate(batches(train, shuffle=True)):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**enc, labels=y).loss / ACCUM
            loss.backward()
            losses.append(loss.item() * ACCUM)
            if (i + 1) % ACCUM == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
        threshold, f1 = best_threshold(dev_gold, predict(dev))
        row = {
            "epoch": epoch,
            "train_loss": round(float(np.mean(losses)), 4),
            "threshold": threshold,
            "dev_macro_f1": round(f1, 4),
        }
        history.append(row)
        print(row, flush=True)
        if best is None or f1 > best["dev_macro_f1"]:
            best = row
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
    train_seconds = time.time() - start

    model.load_state_dict(best_state)
    if args.save:
        model.save_pretrained(args.save)
        tok.save_pretrained(args.save)
    start = time.time()
    probs = predict(test)
    per_segment_ms = 1000 * (time.time() - start) / len(test)
    truncated = sum(len(tok(s.text)["input_ids"]) > MAX_LEN for s in train + dev + test)
    result = {
        "method": f"{MODEL}, full fine-tune",
        "distil": {
            "source": args.distil,
            "paragraphs": len(extra),
            "label_counts": {c: sum(c in s.labels for s in extra) for c in CATEGORIES},
        }
        if args.distil
        else None,
        "settings": {
            "seed": SEED,
            "epochs": EPOCHS,
            "batch": BATCH * ACCUM,
            "lr": LR,
            "max_len": MAX_LEN,
        },
        "chosen_on_dev": best,
        "dev_history": history,
        "train_minutes": round(train_seconds / 60, 1),
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "test_ms_per_segment": round(per_segment_ms, 1),
        "segments_truncated": truncated,
        "test": summary(
            [s.policy for s in test], [s.labels for s in test], to_sets(probs, best["threshold"])
        ),
    }
    RUNS.mkdir(exist_ok=True)
    suffix = f"-distil-{args.distil}" if args.distil else "-retrain" if args.save else ""
    (RUNS / f"encoder-ModernBERT-base{suffix}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "dev_history"}, indent=2))


if __name__ == "__main__":
    main()
