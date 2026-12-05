"""Phase 0 check: can this GPU run QLoRA on a decoder with a classification head?

Trains for a fixed number of steps on the 15 OPP-115 dev policies only (the test policies
are untouched until the train/test re-split) and records peak memory, speed and whether
the loss falls. It measures the stack, not the model's accuracy.

    python finetune/smoke_qlora.py --model Qwen/Qwen2.5-1.5B --steps 100
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

# Transformers 5 fetches Hub kernels by default; Liger's need Triton, which has no native
# Windows build, so loading a model fails before training starts.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig

from noticetrail import opp115

ROOT = Path(__file__).resolve().parent.parent
ZIP = ROOT / "data" / "external" / "opp115" / "OPP-115_v1_0.zip"


def dev_examples() -> list[tuple[str, list[float]]]:
    policies = opp115.load(ZIP)
    dev, _ = opp115.split(list(policies))
    return [
        (s.text, [float(c in s.labels) for c in opp115.CATEGORIES])
        for p in dev
        for s in policies[p]
        if s.text.strip()
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-4)
    args = ap.parse_args()

    torch.manual_seed(0)
    random.seed(0)
    data = dev_examples()

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        num_labels=len(opp115.CATEGORIES),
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
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)

    torch.cuda.reset_peak_memory_stats()
    losses: list[float] = []
    model.train()
    start = time.perf_counter()
    for _ in range(args.steps):
        batch = random.sample(data, args.batch)
        enc = tok(
            [t for t, _ in batch],
            truncation=True,
            max_length=args.max_len,
            padding=True,
            return_tensors="pt",
        ).to(0)
        labels = torch.tensor([y for _, y in batch], device=0)
        loss = model(**enc, labels=labels).loss
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(loss.item())
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    first, last = sum(losses[:10]) / 10, sum(losses[-10:]) / 10
    result = {
        "model": args.model,
        "steps": args.steps,
        "batch": args.batch,
        "max_len": args.max_len,
        "dev_segments": len(data),
        "trainable_params": trainable,
        "seconds": round(elapsed, 1),
        "steps_per_s": round(args.steps / elapsed, 3),
        "peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2),
        "loss_first10": round(first, 4),
        "loss_last10": round(last, 4),
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
    }
    out = Path(__file__).resolve().parent / "runs" / f"smoke-{args.model.split('/')[-1]}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
