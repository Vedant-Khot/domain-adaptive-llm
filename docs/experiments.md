# Experiments log

All runs: GPT-2 small (124M) in `llm_core`, context 256, batch 8, AdamW (weight decay 0.1), Kaggle T4 GPU.
Evaluation set: 265 PubMed abstracts from **2015** (never in training) plus `the-verdict.txt` (general text).

## Summary

| Run | Data | Training | Val ppl (same distribution) | Unseen 2015 ppl | General ppl |
|---|---|---|---|---|---|
| Base GPT-2 | – | – | 34.0 (v4 val) / 28.4 (v5 val) | 28.0 | 41.9 |
| **v4** | 9,986 newest abstracts (one search) | 2 epochs, lr 5e-5 | 34.0 → 22.3 (−34%) | 24.6 (**−12%**) | 60.4 (**+44%**) |
| **v5** | 19,876 abstracts, 2000–2024 excl. 2015, MEDLINE | 1 epoch, lr 2e-5 | 28.4 → 22.5 (−21%) | 22.7 (**−19%**) | 51.5 (**+23%**) |

Targets: unseen domain −15% or better ✅ (v5), general under +10% ❌ (v5).

Kernel versions 1–3 failed and are not training runs: v1 had no internet (phone not verified), v2 sat in the queue and was replaced, v3 hit PubMed's 10k results-per-search limit.

## v4: first full run

- Checkpoint: `kaggle_out/checkpoints/medical-gpt2.pt`
- The −34% on same-distribution validation shrank to **−12% on unseen 2015 abstracts**. The model partly fitted the style and topics of one batch of recent papers.
- **+44% general perplexity**: strong forgetting.
- Samples: it sounds more like a paper but gets facts wrong.
  - Base: "Myocardial infarction is caused by … a clot or blockage of the coronary arteries" ✅
  - v4: "… a large volume of blood in the ventricles" ❌
  - v4: "most common side effect of chemotherapy is transient death" ❌

## v5: fixes 1 (diverse data) and 2 (gentle training)

- Checkpoint: `kaggle_out_v5/checkpoints/medical-gpt2.pt`
- Unseen gain improved: **−19%**. Same-distribution validation (22.5) ≈ unseen test (22.7), so it generalizes instead of memorizing.
- Forgetting halved: **+23%**, still above target.
- Samples:
  - "Myocardial infarction is caused by an acute coronary syndrom-o-sclerosis of the coronary arteries … atherogenesis". Closer to correct, with a made-up word.
  - "Side effect of chemotherapy is" → writes a study introduction ("We investigated…"), not an answer.
  - "The weather today in London is good. But the weather has changed a lot in recent years.<|endoftext|>Fluorochromatographic analysis…" → **normal English, then a switch to paper style.** This suggests a style bias rather than lost grammar (not yet confirmed).

## Conclusions so far

1. Data diversity matters more than amount for generalization.
2. A lower learning rate and fewer epochs reduce forgetting, but not enough on their own.
3. At 124M the model learns domain **style and vocabulary**, not reliable **facts**.
4. The general-text test is too small (one story) to give an exact number. The direction is reliable.

## Probe check of v5 (2026-12-12, local CPU)

Base GPT-2 vs v5 with no further training. Grammar and fact tests compare which sentence of each pair the model finds more likely.

| Test | Base | v5 |
|---|---|---|
| Grammar pairs ("dogs are" vs "dogs is"), 8 | 7/8 | **8/8** |
| Fact pairs (insulin from pancreas vs liver), 6 | 6/6 | 6/6 |
| Simple English prompts | Normal | Normal, then sometimes drifts into papers ("…patients in the primary care system", or `<|endoftext|>` followed by an abstract) |
| Medical prompts (free generation) | Mostly **correct**: "Insulin is produced by the pancreas", "Hypertension means high blood pressure" | Mostly **wrong**: "Metformin … to treat multiple myeloma", "Insulin is produced by the enzyme F(2)" |

Conclusions:
- **English isn't lost.** Grammar is intact (8/8), and simple prompts give fluent English. The +23% general perplexity comes from a **style bias** (it prefers paper style), not from broken English.
- **Facts didn't improve and generation got worse.** v5 still *recognizes* true facts (6/6 when choosing), but when writing freely it produces confident false statements in paper style. Domain adaptation at 124M taught the style, not reliable knowledge.
- Small test sets (8 and 6 pairs): indicative, not conclusive.
