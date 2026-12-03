# Fine-tuning the section classifier

Work in progress: does a small model fine-tuned on this laptop label policy sections
better than the prompted gemma3:4b classifier (OPP-115 test macro F1 0.657)?

The training stack lives in its own environment because of its size (CUDA PyTorch):

```bash
py -3.13 -m venv finetune/.venv
finetune/.venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cu130
finetune/.venv/Scripts/python -m pip install -r finetune/requirements.txt -e .
```

## Split and baseline (3 December 2026)

`make_split.py` froze the split before any training (seed 20261203, `splits.json`): the
15 OPP-115 dev policies keep their role (choices of prompts, thresholds, hyper-parameters),
and the 100 policies that were the prompted baseline's test set become 65 for training and
35 held out.

| Part | Policies | Segments |
|---|---|---|
| dev | 15 | 607 |
| train | 65 | 2,083 |
| test | 35 | 1,102 |

`score_baseline.py` scores the prompted gemma3:4b classifier from its cached labels (no new
model calls). It first re-derives the published 100-policy score (0.657) as a check.

| Method | Test macro F1 (35 policies) | 95% interval | Without Do Not Track |
|---|---|---|---|
| gemma3:4b, prompted | 0.663 | 0.623–0.693 | 0.646 |

Intervals resample policies. Do Not Track has only 12 test segments, so the macro F1 is also
reported without it.

## Stack check (3 December 2026)

`smoke_qlora.py` trains QLoRA adapters (4-bit NF4 base, LoRA rank 16 on every
projection, classification head) on the 15 OPP-115 dev policies only. It checks the
stack, not accuracy. RTX 3050 6 GB Laptop GPU, native Windows, batch 4, 512 tokens:

| Model | Steps | Peak GPU memory | Steps/s | Loss, first → last 10 steps |
|---|---|---|---|---|
| Qwen2.5-1.5B | 100 | 2.27 GB | 0.97 | 0.560 → 0.248 |
| Qwen2.5-3B | 30 | 3.53 GB | 0.56 | 0.881 → 0.415 |

Both fit with room to spare. Raw results are in `runs/`.

Notes:
- Transformers 5 loads Hub kernels by default, and the Liger kernels need Triton, which has
  no native Windows build. The script sets `USE_HUB_KERNELS=NO`.
- Qwen2.5-3B is under the Qwen Research Licence; weights fine-tuned from it are not
  published. Qwen2.5-1.5B is Apache 2.0.
