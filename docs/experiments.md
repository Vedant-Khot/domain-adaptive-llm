# Experiments log

All training runs: GPT-2 small (124M) in `llm_core`, context 256, batch 8, AdamW (weight decay 0.1), Kaggle T4 GPU.
Evaluation set: 265 PubMed abstracts from **2015** (never in training) plus `the-verdict.txt` (general text).

## Versions

| Version | Date | What it was | Result | Page |
|---|---|---|---|---|
| v1 | 2026-12-10 | First Kaggle push | ❌ No internet (phone not verified) | [v1](experiments/v1.md) |
| v2 | 2026-12-10 | Re-push after verification | ⏸ Stuck in the GPU queue, replaced | [v2](experiments/v2.md) |
| v3 | 2026-12-11 | First run with internet | ❌ PubMed 10k results-per-search limit | [v3](experiments/v3.md) |
| v4 | 2026-12-11 | First full training: 1 search, 2 epochs, lr 5e-5 | ✅ −12% medical, +44% general | [v4](experiments/v4.md) |
| **v5** | 2026-12-11 | Diverse years + gentle training (1 epoch, lr 2e-5) | ✅ −19% medical, +23% general (**current model**) | [v5](experiments/v5.md) |
| adapters | 2026-12-14 | Phase 3: Qwen3-0.6B + one LoRA adapter per topic | ✅ heart failure −17%, hypertension −18%; general −15% (no forgetting) | [adapters](experiments/adapters.md) |

## Results summary

| Run | Val ppl (same distribution) | Unseen 2015 ppl | General ppl |
|---|---|---|---|
| Base GPT-2 | 34.0 (v4 val) / 28.4 (v5 val) | 28.0 | 41.9 |
| v4 | 34.0 → 22.3 (−34%) | 24.6 (**−12%**) | 60.4 (**+44%**) |
| v5 | 28.4 → 22.5 (−21%) | 22.7 (**−19%**) | 51.5 (**+23%**) |

Targets: unseen domain −15% or better ✅ (v5), general under +10% ❌ (v5).

## Conclusions so far

1. Data diversity matters more than amount for generalization (v4 → v5).
2. A lower learning rate and fewer epochs reduce forgetting, but not enough on their own.
3. English isn't lost (grammar 8/8 in v5). The general perplexity rise is a **style bias**.
4. At 124M with raw abstracts, the model learns domain **style**, not reliable **facts**.
5. The general-text test is small (one story): the direction is reliable, the exact number isn't.

New runs get a new page: `experiments/vN.md`, plus a row in both tables above.
