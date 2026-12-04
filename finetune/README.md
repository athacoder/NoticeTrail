# Fine-tuning the section classifier

Work in progress: does a small model fine-tuned on this laptop label policy sections
better than the prompted gemma3:4b classifier (OPP-115 test macro F1 0.657)? Yes: every
model trained on 65 policies beats it by a wide margin, from a TF-IDF classifier (0.736) to
QLoRA-tuned Qwen2.5 (0.79–0.81). Tables below.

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

## Cheap baselines (3 December 2026)

Both train on the 65 train policies. Their settings and one global decision threshold were
chosen on the 15 dev policies; each was scored on the 35 test policies once.

| Method | Chosen on dev | Test macro F1 | 95% interval | Without Do Not Track |
|---|---|---|---|---|
| gemma3:4b, prompted (above) | — | 0.663 | 0.623–0.693 | 0.646 |
| TF-IDF (1–2 grams) + logistic regression (`tfidf_lr.py`) | C 8, threshold 0.40 | 0.736 | 0.711–0.758 | 0.729 |
| ModernBERT-base, full fine-tune (`encoder.py`) | epoch 5 of 5, threshold 0.25 | **0.779** | 0.750–0.801 | 0.776 |

- A word-count classifier trained in 20 seconds beats the prompted 4B model, and the
  intervals do not overlap. The labelled data matters more than model size here.
- ModernBERT-base (149M parameters, Apache 2.0): 8.6 minutes to train, 4.58 GB peak GPU
  memory, 8.4 ms per section on the test set. No section exceeded 512 tokens.
- The largest gain over the prompted model is Third Party Sharing/Collection (F1 0.86
  against 0.58). Do Not Track is the one category where the prompted model is level
  (0.81 against 0.80, on 12 segments). Every category is in `runs/`.
- This was the bar the QLoRA decoders (Phase 3) had to clear. The trained encoder
  weights were not saved; Phase 6 retrains with the same seed and checks the dev score.

## QLoRA decoders (4 December 2026)

`qlora.py`: 4-bit NF4 base, LoRA rank 16 on every projection, classification head, trained
on the 65 train policies for 3 epochs (learning rate 2e-4, batch 16, 512 tokens). The epoch
and one global threshold were chosen on dev; each model was scored on the test policies once.

| Method | Dev macro F1 | Test macro F1 | 95% interval | Without Do Not Track | Train time | Peak GPU | ms per section |
|---|---|---|---|---|---|---|---|
| gemma3:4b, prompted | — | 0.663 | 0.623–0.693 | 0.646 | — | — | — |
| ModernBERT-base, full fine-tune | 0.756 | 0.779 | 0.750–0.801 | 0.776 | 8.6 min | 4.58 GB | 8.4 |
| Qwen2.5-1.5B, QLoRA | **0.770** | 0.788 | 0.755–0.812 | **0.791** | 33 min | 2.52 GB | 44.8 |
| Qwen2.5-3B, QLoRA | 0.764 | **0.806** | 0.778–0.825 | 0.789 | ~49 min* | 3.99 GB | 81.0 |

\* The laptop slept during epochs 2 and 3, so the recorded wall clock (700 min) is wrong;
epoch 1 took 16.3 min with no sleep.

- Every fine-tuned model beats the prompted 4B model by 0.12–0.14 macro F1, with
  intervals that do not overlap it.
- The 3B model's test lead over 1.5B comes almost entirely from Do Not Track (F1 0.96
  against 0.76), which has 12 test segments. Without that category the two are level
  (0.789 against 0.791), and on dev the 1.5B model is ahead. By the rule set before
  training (model choice on dev only), Qwen2.5-1.5B is the decoder carried into Phase 6.
- The three fine-tuned models' intervals overlap. Whether any of them beats the others
  is for the paired test in Phase 7, not this table.
- The 1.5B model costs 5x the encoder's time per section for at most a 0.01 gain.
- Adapters are saved in `adapters/` (git-ignored: trained on OPP-115 labels, and Qwen2.5-3B's
  licence bars publishing its derivatives).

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
