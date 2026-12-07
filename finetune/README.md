# Fine-tuning the section classifier

Does a small model fine-tuned on this laptop label policy sections better than the
prompted gemma3:4b classifier? On OPP-115, yes. Every model trained on 65 policies beats
the prompted model's 0.663 test macro F1 (35 policies) by a wide margin. The scores run from
a TF-IDF classifier at 0.736 to QLoRA-tuned Qwen2.5 at 0.79–0.81. The adopted model,
ModernBERT-base exported to ONNX, scores 0.782 on a CPU in 43 ms per section; the prompted
model takes 1.8 s. Against the prompted model it passes a paired non-inferiority gate as
IMPROVED (+0.119 macro F1, 90% interval +0.090 to +0.149). Whether the gain carries over to
Indian policies waits on the hand-labelled set (Phase 5, below).

| Phase | Result |
|---|---|
| Baselines | TF-IDF + logistic regression 0.736; ModernBERT-base 0.779 |
| QLoRA decoders | Qwen2.5-1.5B 0.788, Qwen2.5-3B 0.806; intervals overlap the encoder's |
| Serving | ONNX fp32 CPU keeps accuracy at 42x the prompted model's speed; int8 costs 0.06 |
| Gate | Encoder and 1.5B decoder both IMPROVED; encoder adopted on cost |
| Distillation | Adding 1,388 machine-labelled Indian paragraphs leaves OPP-115 unchanged (0.778, 0.791 against 0.784) |
| Indian set | 300 paragraphs drawn; waiting on human labels |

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
- This was the bar the QLoRA decoders (Phase 3) had to clear. These encoder weights were
  not saved; Phase 6 retrained with the same seed (below).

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

## Cost to run, and quantization (5 December 2026)

`serve_eval.py` labels the 35 test policies one section at a time, as Noticetrail does,
with each model's dev-chosen threshold. Latency includes tokenization. Same laptop:
RTX 3050 6 GB Laptop GPU, Intel Core (family 6, model 183) CPU.

The encoder was retrained with the same seed to keep its weights (`encoder.py --save`).
GPU training is not bit-for-bit repeatable: the retrain reached dev 0.754 (first run
0.756), chose the same epoch and threshold, and scored 0.784 on test (first run 0.779).
The rows below use the retrained weights.

| Model | Runs on | Test macro F1 | 95% interval | ms per section | Speed-up vs gemma3:4b | On disk |
|---|---|---|---|---|---|---|
| gemma3:4b, prompted | Ollama | 0.663 | 0.623–0.693 | 1,805 | 1x | 3.3 GB |
| ModernBERT-base, PyTorch bf16 | GPU | 0.784 | 0.760–0.803 | 19.8 | 91x | 574 MB |
| ModernBERT-base, ONNX fp32 | CPU | 0.782 | 0.758–0.801 | 42.9 | 42x | 573 MB |
| ModernBERT-base, ONNX int8 (dynamic) | CPU | 0.723 | 0.689–0.753 | 23.7 | 76x | 145 MB |
| Qwen2.5-1.5B QLoRA (NF4 base + adapter) | GPU | 0.793 | 0.759–0.816 | 88.7 | 20x | 71 MB adapter + base |

gemma3:4b's latency is from its original run's cache (one Ollama call per section); no new
calls were made.

- ONNX fp32 on the CPU keeps the encoder's accuracy (0.782 against 0.784) and needs no GPU
  at all, at 42x the prompted model's speed.
- Dynamic int8 quantization costs the encoder 0.06 macro F1. It halves CPU latency and
  shrinks the file 4x, but the loss is larger than the gap between any two fine-tuned
  models. A better int8 recipe would have to be chosen on dev, not on these numbers.
- The decoder is already 4-bit, so its quantization cost is inside the Phase 3 score. One
  section at a time it scores 0.793 (0.788 in padded batches; the batches pad, and NF4
  arithmetic is not exactly order-independent). Peak GPU memory 1.21 GB.
- The planned GGUF export of the decoder was dropped: llama.cpp's converter supports
  classification heads only for BERT-family models (and one Qwen3.5-based judge), not
  `Qwen2ForSequenceClassification`, and Ollama has no classification output (checked
  5 December 2026 against both repositories' code).
- Exported ONNX files and the retrained weights are in `models/` (git-ignored).

## Gate (5 December 2026)

`gate.py` runs Tripwire's non-inferiority verdict (margin 0.03, alpha 0.05 per side) on the
macro F1 difference against the prompted gemma3:4b, with policies resampled in pairs
(10,000 draws). The rule, the margin and the candidate were written into the script before
its first run. Each category is also tested, with Tripwire's Benjamini–Hochberg
adjustment; a category that is significantly worse would block.

| Candidate | Δ macro F1 | 90% interval | Verdict | Blocking categories |
|---|---|---|---|---|
| ModernBERT-base, ONNX fp32, CPU | +0.119 | +0.090 to +0.149 | IMPROVED | none |
| Qwen2.5-1.5B QLoRA, NF4 + adapter, GPU | +0.130 | +0.095 to +0.165 | IMPROVED | none |

- Both improve on every category except Do Not Track (12 segments), where neither
  difference is significant (+0.04 and −0.02). The largest gain is Third Party
  Sharing/Collection (+0.28 and +0.30).
- Adopted: the ONNX encoder becomes Noticetrail's section classifier of record. It was
  chosen as the candidate before the gate on cost: no GPU, 43 ms per section, 573 MB.
- What adoption changes today: the benchmark result. The weekly pipeline does not use
  section categories (Group B extraction picks sections by keyword triggers), so no
  weekly report changes. Routing extraction by category would be a separate change with
  its own measurement.
- Not gated yet: Indian policies. That needs the hand-labelled set (Phase 5).
- Tripwire computes its interval with a BCa bootstrap over independent cases. Here the
  case is a policy and the metric is a corpus-level macro F1, so the interval is a
  percentile bootstrap over paired policy draws; the verdict rule is Tripwire's.

## Distillation on Indian paragraphs (Phase 4, 5 December 2026)

Can unlabelled Indian text help? `distil_data.py` drew Indian paragraphs from the live
snapshot, using the Phase 5 paragraph rule, at most 20 per policy. It skipped the 30 test
set apps, every app sharing a policy group with them, and any paragraph whose text is in
the test set. That left 1,388 paragraphs from 71 policies, short of the planned 2,000.
The policies outside the test set ran out. `encoder.py --distil` adds them to the 65 OPP-115
training policies, labelled in one of two ways:

- **teacher**: qwen2.5:7b, prompted with Noticetrail's classifier (OPP-115 dev macro F1
  0.631, level with gemma3:4b's 0.634; no failures, about 3 s per paragraph).
- **self**: the adopted ONNX encoder at its dev threshold.

The student is ModernBERT-base, not the best decoder as first planned: it is the adopted
model and trains in 8 minutes instead of 33. Epoch and threshold were chosen on OPP-115
dev; each was scored on the 35 test policies once.

| Training data | Dev macro F1 | Test macro F1 | 95% interval | Without Do Not Track |
|---|---|---|---|---|
| OPP-115 only (adopted, retrained) | 0.754 | 0.784 | 0.761–0.803 | 0.776 |
| + 1,388 teacher-labelled Indian paragraphs | 0.759 | 0.778 | 0.747–0.798 | 0.770 |
| + 1,388 self-labelled Indian paragraphs | 0.753 | 0.791 | 0.755–0.816 | 0.790 |

- On OPP-115 the three are level: differences under 0.01, intervals overlapping. The
  extra paragraphs neither help nor hurt on US policies. That is what this table can show.
  The question is Indian policies, and that waits on Phase 5.
- The teacher labels 60% of paragraphs Other (826 of 1,388) and only 2 Do Not Track. The
  encoder labels 58% Other, finds more First Party Collection (523 against 338), and
  labels no Do Not Track at all. Indian policies rarely mention Do Not Track.
- `score_indian.py` scores all three encoders and the 1.5B decoder on the Indian set,
  once, when its labels are complete.

## Indian test set (Phase 5, in progress)

Does the gain carry over to Indian policies, which none of the models saw? That needs
human labels on Indian text, drawn before any model labels it.

`indian_sample.py` drew the set once (seed 20261205, 5 December 2026): 30 policies from the
live snapshot, one per policy group, across 12 sectors, no government apps, and 10
paragraphs from each (300). Sixty of them (2 per policy) are marked for a second labeller.
`indian/sample.csv` (ids only) is committed; the text stays local.

The unit is a paragraph, not a Noticetrail section. Sections are cut for extraction
(median 1,359 characters, a tenth near the 4,000 cap) and would overflow the classifiers'
512-token input; OPP-115 segments are paragraphs (median 377). A block under 200
characters joins the next, and one over 1,500 splits at sentence ends: the sample's median
is 374 characters.

To label (only the paragraph and the category definitions are shown, never a model's
answer; the definitions are the prompted classifier's). Run from the repository root with
the finetune environment, which has scikit-learn; `AS` and `XY` stand for the two
labellers' initials:

```bash
finetune/.venv/Scripts/python finetune/label_indian.py next --labeller AS            # all 300; q to stop, resumes
finetune/.venv/Scripts/python finetune/label_indian.py next --labeller XY --second   # second person, 60 items
finetune/.venv/Scripts/python finetune/label_indian.py fix --labeller AS --item 17   # correct one label
finetune/.venv/Scripts/python finetune/label_indian.py agreement --first AS --second XY
```

The first labeller's labels are the gold standard. Agreement is Cohen's kappa per category
on the 60 shared items. Labels are frozen before any model is scored on the set. These 30
apps are kept out of the distillation data (Phase 4).

When every paragraph has its first label, one run scores the prompted gemma3:4b, the three
ModernBERT encoders and the Qwen2.5-1.5B decoder. Each model uses its OPP-115 dev
threshold, and each gets the Phase 7 gate against the prompted model, now on Indian
policies. The script refuses to run a second time:

```bash
finetune/.venv/Scripts/python finetune/score_indian.py --labeller AS   # writes runs/indian.json
```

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
