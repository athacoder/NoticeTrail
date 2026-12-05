"""Phase 6: what each classifier costs to run, and what quantization does to its accuracy.

One section at a time (how Noticetrail labels a policy), on the 35 test policies, with each
model's threshold as chosen on dev. Latency includes tokenization.

- Encoder (retrained ModernBERT-base): PyTorch on the GPU, then ONNX fp32 and dynamic int8
  on the CPU.
- Decoder (Qwen2.5-1.5B): as trained, 4-bit NF4 base plus the LoRA adapter, on the GPU.
  llama.cpp cannot convert a Qwen2 classification head to GGUF and Ollama has no
  classification output, so there is no GGUF variant.
- gemma3:4b: latency from the cached original run (Ollama, same laptop); no new calls.

    python finetune/serve_eval.py
"""

from __future__ import annotations

import os

os.environ.setdefault("USE_HUB_KERNELS", "NO")  # Hub kernels need Triton: no native Windows build

import json
import platform
import sqlite3
import statistics
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from common import CATEGORIES, ROOT, RUNS, ZIP, load_splits, segments, summary, to_sets
from onnxruntime.quantization import QuantType, quantize_dynamic
from peft import PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig

from noticetrail import opp115
from noticetrail.categorize import text_hash

HERE = Path(__file__).resolve().parent
ENCODER = HERE / "models" / "ModernBERT-base"
ONNX_DIR = HERE / "models" / "ModernBERT-base-onnx"
ADAPTER = HERE / "adapters" / "Qwen2.5-1.5B"
DECODER_BASE = "Qwen/Qwen2.5-1.5B"
MAX_LEN = 512
WARMUP = 5


def timed(texts: list[str], run) -> tuple[np.ndarray, float]:
    """Probabilities one text at a time, and mean milliseconds per text."""
    for t in texts[:WARMUP]:
        run(t)
    out, start = [], time.perf_counter()
    for t in texts:
        out.append(run(t))
    return np.stack(out), 1000 * (time.perf_counter() - start) / len(texts)


def onnx_classifier(path: Path, tok) -> Callable[[str], np.ndarray]:
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    def run(text: str) -> np.ndarray:
        enc = tok(text, truncation=True, max_length=MAX_LEN, return_tensors="np")
        logits = sess.run(
            ["logits"], {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}
        )[0]
        return (1 / (1 + np.exp(-logits)))[0]

    return run


def encoder_classifier(path: Path) -> Callable[[str], np.ndarray]:
    """A saved encoder classifier in PyTorch bf16, on the GPU."""
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).to("cuda").eval()

    @torch.no_grad()
    def run(text: str) -> np.ndarray:
        enc = tok(text, truncation=True, max_length=MAX_LEN, return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return torch.sigmoid(model(**enc).logits.float())[0].cpu().numpy()

    return run


def decoder_classifier() -> Callable[[str], np.ndarray]:
    """The Qwen2.5-1.5B classifier as trained: 4-bit NF4 base plus the LoRA adapter, on the GPU."""
    tok = AutoTokenizer.from_pretrained(DECODER_BASE)
    base = AutoModelForSequenceClassification.from_pretrained(
        DECODER_BASE,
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
    base.config.pad_token_id = tok.pad_token_id or tok.eos_token_id
    model = PeftModel.from_pretrained(base, ADAPTER).eval()

    @torch.no_grad()
    def run(text: str) -> np.ndarray:
        enc = tok(text, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(0)
        return torch.sigmoid(model(**enc).logits.float())[0].cpu().numpy()

    return run


def size_mb(path: Path) -> float:
    files = [path] if path.is_file() else [p for p in path.rglob("*") if p.is_file()]
    return round(sum(p.stat().st_size for p in files) / 2**20, 1)


def main() -> None:
    test = segments(opp115.load(ZIP), load_splits()["test"])
    texts = [s.text for s in test]
    policy_of, gold = [s.policy for s in test], [s.labels for s in test]
    rows = []

    def record(name: str, probs: np.ndarray, ms: float, threshold: float, **extra) -> None:
        row = {
            "method": name,
            "threshold": threshold,
            "ms_per_section": round(ms, 1),
            **extra,
            "test": summary(policy_of, gold, to_sets(probs, threshold)),
        }
        rows.append(row)
        print(
            json.dumps(
                {k: v for k, v in row.items() if k != "test"}
                | {"macro_f1": row["test"]["macro_f1"]}
            ),
            flush=True,
        )

    # Encoder, PyTorch on the GPU.
    enc_threshold = json.loads((RUNS / "encoder-ModernBERT-base-retrain.json").read_text())[
        "chosen_on_dev"
    ]["threshold"]
    tok = AutoTokenizer.from_pretrained(ENCODER)
    torch.cuda.reset_peak_memory_stats()
    encoder_gpu = encoder_classifier(ENCODER)
    probs, ms = timed(texts, encoder_gpu)
    record(
        "ModernBERT-base, PyTorch bf16, GPU",
        probs,
        ms,
        enc_threshold,
        peak_gpu_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2),
        disk_mb=size_mb(ENCODER),
    )

    # Encoder, ONNX on the CPU. Exported in fp32 with eager attention, then int8 weights.
    ONNX_DIR.mkdir(parents=True, exist_ok=True)
    fp32, int8 = ONNX_DIR / "model.onnx", ONNX_DIR / "model-int8.onnx"
    if not fp32.exists():
        cpu_model = AutoModelForSequenceClassification.from_pretrained(
            ENCODER, attn_implementation="eager"
        ).eval()
        sample = tok(
            ["a short example", "a second, longer example sentence"],
            padding=True,
            return_tensors="pt",
        )
        batch, seq = torch.export.Dim("batch"), torch.export.Dim("seq", max=MAX_LEN)
        torch.onnx.export(
            cpu_model,
            (),
            str(fp32),
            kwargs={"input_ids": sample["input_ids"], "attention_mask": sample["attention_mask"]},
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_shapes={"input_ids": {0: batch, 1: seq}, "attention_mask": {0: batch, 1: seq}},
            external_data=False,
        )
    if not int8.exists():
        quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8)
    for name, path in (("ONNX fp32", fp32), ("ONNX int8", int8)):
        probs, ms = timed(texts, onnx_classifier(path, tok))
        record(f"ModernBERT-base, {name}, CPU", probs, ms, enc_threshold, disk_mb=size_mb(path))
    encoder_gpu = None  # frees the encoder before the decoder's peak memory is measured
    torch.cuda.empty_cache()

    # Decoder as trained: 4-bit base plus adapter, on the GPU.
    dec_threshold = json.loads((RUNS / "qlora-Qwen2.5-1.5B.json").read_text())["chosen_on_dev"][
        "threshold"
    ]
    torch.cuda.reset_peak_memory_stats()
    probs, ms = timed(texts, decoder_classifier())
    record(
        "Qwen2.5-1.5B QLoRA, NF4 + adapter, GPU",
        probs,
        ms,
        dec_threshold,
        peak_gpu_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2),
        disk_mb=size_mb(ADAPTER),
    )

    # gemma3:4b latency from the original cached run.
    fingerprint = json.loads(
        (ROOT / "data" / "metrics" / "opp115-test-gemma3_4b.json").read_text()
    )["fingerprint"]
    conn = sqlite3.connect(ROOT / "data" / "bench.db")
    latency = dict(
        conn.execute(
            "SELECT text_hash, latency_ms FROM category_label WHERE fingerprint = ?", (fingerprint,)
        )
    )
    gemma_ms = [latency[text_hash(t)] for t in texts]

    result = {
        "machine": {
            "cpu": platform.processor(),
            "gpu": torch.cuda.get_device_name(0),
            "onnxruntime": ort.__version__,
            "torch": torch.__version__,
        },
        "gemma3_4b_cached": {
            "ms_per_section_mean": round(statistics.mean(gemma_ms), 1),
            "ms_per_section_median": statistics.median(gemma_ms),
            "note": "Ollama, one call per section, from the original run's cache",
        },
        "runs": rows,
    }
    (RUNS / "serve.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result["gemma3_4b_cached"], indent=2))


if __name__ == "__main__":
    main()
