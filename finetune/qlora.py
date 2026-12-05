"""Methods 3 and 4: a decoder with a classification head, trained with QLoRA.

4-bit NF4 base, LoRA rank 16 on every projection, trained on the 65 train policies. The
epoch and one global threshold are chosen on the 15 dev policies; the 35 test policies are
scored once, with the chosen epoch's adapter. The adapter is saved under `adapters/`, which
stays local (trained on OPP-115 labels; Qwen2.5-3B's licence also bars publishing it).

    python finetune/qlora.py --model Qwen/Qwen2.5-1.5B
"""

from __future__ import annotations

import argparse
import os

os.environ.setdefault("USE_HUB_KERNELS", "NO")  # Hub kernels need Triton: no native Windows build

import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from common import CATEGORIES, RUNS, ZIP, best_threshold, load_splits, segments, summary, to_sets
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BitsAndBytesConfig,
    get_linear_schedule_with_warmup,
)

from noticetrail import opp115

ADAPTERS = Path(__file__).resolve().parent / "adapters"
SEED = 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-len", type=int, default=512)
    args = ap.parse_args()
    name = args.model.split("/")[-1]

    random.seed(SEED)
    torch.manual_seed(SEED)
    policies = opp115.load(ZIP)
    splits = load_splits()
    train, dev, test = (segments(policies, splits[k]) for k in ("train", "dev", "test"))

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        num_labels=len(CATEGORIES),
        problem_type="multi_label_classification",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
        dtype=torch.bfloat16,
        device_map={"": 0},
    )
    model.config.pad_token_id = tok.pad_token_id
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(
        model,
        LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            task_type="SEQ_CLS",
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        ),
    )

    def batches(segs: list[opp115.Segment], order: list[int], size: int):
        for i in range(0, len(order), size):
            part = [segs[j] for j in order[i : i + size]]
            enc = tok(
                [s.text for s in part],
                truncation=True,
                max_length=args.max_len,
                padding=True,
                return_tensors="pt",
            ).to(0)
            y = torch.tensor([[float(c in s.labels) for c in CATEGORIES] for s in part], device=0)
            yield enc, y

    @torch.no_grad()
    def predict(segs: list[opp115.Segment]) -> np.ndarray:
        model.eval()
        # Length-sorted batches waste less padding; rows are put back in order afterwards.
        order = sorted(range(len(segs)), key=lambda i: len(segs[i].text))
        out = np.zeros((len(segs), len(CATEGORIES)), dtype=np.float32)
        done = 0
        for enc, _ in batches(segs, order, 8):
            probs = torch.sigmoid(model(**enc).logits.float()).cpu().numpy()
            out[order[done : done + len(probs)]] = probs
            done += len(probs)
        return out

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
    steps = args.epochs * -(-len(train) // (args.batch * args.accum))
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    dev_gold = [s.labels for s in dev]
    history, best, best_state = [], None, None
    torch.cuda.reset_peak_memory_stats()
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = list(range(len(train)))
        random.shuffle(order)
        losses = []
        for i, (enc, y) in enumerate(batches(train, order, args.batch)):
            loss = model(**enc, labels=y).loss / args.accum
            loss.backward()
            losses.append(loss.item() * args.accum)
            if (i + 1) % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
        threshold, f1 = best_threshold(dev_gold, predict(dev))
        row = {
            "epoch": epoch,
            "train_loss": round(float(np.mean(losses)), 4),
            "threshold": threshold,
            "dev_macro_f1": round(f1, 4),
            "minutes": round((time.time() - start) / 60, 1),
        }
        history.append(row)
        print(row, flush=True)
        if best is None or f1 > best["dev_macro_f1"]:
            best = row
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.named_parameters() if v.requires_grad
            }
    train_minutes = (time.time() - start) / 60

    missing, unexpected = model.load_state_dict(best_state, strict=False)
    assert not unexpected, unexpected[:3]
    model.save_pretrained(ADAPTERS / name)
    start = time.time()
    probs = predict(test)
    per_segment_ms = 1000 * (time.time() - start) / len(test)
    result = {
        "method": f"{args.model}, QLoRA (NF4, r 16, all projections) + classification head",
        "settings": {
            "seed": SEED,
            "epochs": args.epochs,
            "batch": args.batch * args.accum,
            "lr": args.lr,
            "max_len": args.max_len,
        },
        "trainable_params": sum(p.numel() for p in trainable),
        "chosen_on_dev": best,
        "dev_history": history,
        "train_minutes": round(train_minutes, 1),
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "test_ms_per_segment": round(per_segment_ms, 1),
        "test": summary(
            [s.policy for s in test], [s.labels for s in test], to_sets(probs, best["threshold"])
        ),
    }
    RUNS.mkdir(exist_ok=True)
    (RUNS / f"qlora-{name}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "dev_history"}, indent=2))


if __name__ == "__main__":
    main()
