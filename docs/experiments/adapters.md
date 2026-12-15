# Topic adapters (phase 3, D20/D21)

**Model:** Qwen3-0.6B + one LoRA adapter per topic (r16, alpha 32, all attention + MLP projections, 10.1M trainable params = 1.7%).
**Training:** about 18,000 PubMed abstracts per topic (`"<topic>"[tiab]`, MEDLINE, 2000–2024), 1 epoch, lr 2e-4, cosine, context 512, 16 sequences per step.
**Test:** MedQuAD questions that contain the topic word. The score is the perplexity of NIH's reference answer given the question (`answer_ppl`), plus general English (`general_ppl`, the-verdict.txt).
**Keep rule:** answer_ppl below base, and general_ppl at most +10%.
**Code:** `train_lora.py`, run by `kaggle_adapters/run.py` (Kaggle) or `colab_adapters.ipynb` (Colab).

## Results

| Topic | Test questions | answer_ppl, base → adapted | general_ppl, base → adapted | Result |
|---|---|---|---|---|
| Heart failure | 28 | 6.94 → 5.79 (**−17%**) | 44.45 → 37.95 (−15%) | ✅ kept, live on Ask |
| Hypertension | 37 | 7.88 → 6.48 (**−18%**) | 44.45 → 37.44 (−16%) | ✅ kept, live on Ask |
| Type 2 diabetes | 150 | 9.64 → – | – | ⏳ retraining (out of memory) |
| Asthma | 16 | 10.46 → – | – | ⏳ retraining (out of memory) |
| Depression | 18 | 10.83 → – | – | ⏳ retraining (out of memory) |

## Phase 3b: Qwen3-1.7B + Stage 2 Q&A SFT (Local RTX 5060 Ti, 2026-12-14/15)

**Model:** `Qwen/Qwen3-1.7B` (`bfloat16`) + LoRA (`r=16`, `alpha=32`), 20,000 PubMed abstracts (`2000–2024`) + MedlinePlus pages (used once, leak-filtered) + Stage 2 Q&A SFT (`--sft`, `PubMedQA` / non-test `MedQuAD`).

| Topic | Test Qs | `answer_ppl` (base → adapted) | `general_ppl` (base → adapted) | SFT pairs | Result |
|---|---|---|---|---|---|
| Diabetes | 150 | 14.66 → 5.64 (−62%) | 37.03 → 25.40 (−31%) | 338 | ✅ kept, live on Ask |
| Hypertension | 37 | 12.77 → 4.80 (−62%) | 37.03 → 25.31 (−32%) | 348 | ✅ kept, live on Ask |
| Heart failure | 28 | 10.97 → 4.29 (−61%) | 37.03 → 25.39 (−31%) | 309 | ✅ kept, live on Ask |
| Asthma | 16 | 19.65 → 6.20 (−68%) | 37.03 → 25.45 (−31%) | 316 | ✅ kept, live on Ask |
| Depression | 18 | 16.75 → 6.14 (−63%) | 37.03 → 25.16 (−32%) | 333 | ✅ kept, live on Ask |
| Stroke | 68 | 13.80 → 5.07 (−63%) | 37.03 → 25.15 (−32%) | 331 | ✅ kept, live on Ask |
| Alzheimer's | 51 | 13.40 → 5.25 (−61%) | 37.03 → 25.26 (−32%) | 304 | ✅ kept, live on Ask |
| Parkinson's | 67 | 15.66 → 5.72 (−63%) | 37.03 → 25.30 (−32%) | 304 | ✅ kept, live on Ask |
| Kidney disease | 150 | 15.46 → 5.88 (−62%) | 37.03 → 25.57 (−31%) | 302 | ✅ kept, live on Ask |
| Epilepsy | 97 | 16.00 → 5.88 (−63%) | 37.03 → 25.34 (−32%) | 304 | ✅ kept, live on Ask |
| Anemia | 145 | 12.89 → 4.99 (−61%) | 37.03 → 25.46 (−31%) | 304 | ✅ kept, live on Ask |
| Osteoporosis | 36 | 11.09 → 4.76 (−57%) | 37.03 → 25.50 (−31%) | 304 | ✅ kept, live on Ask |

## What we learned

1. **LoRA did not cause forgetting.** General English perplexity *dropped* about 15%, while full fine-tuning of GPT-2 raised it 23% (v5). The base weights are frozen, and PubMed is formal English, close in style to the general text.
2. **Small test sets.** Only 16–37 MedQuAD questions for most topics (150 for diabetes), so the numbers are rough. More test words (e.g. "hypertension" as well as "blood pressure") would help.
3. **Answer style shifted.** In a manual check, answers with an adapter sound like an abstract ("Heart failure is a complex condition characterized by…"). Without it, the model gave a shorter, patient-style list of symptoms. Lower perplexity on NIH answers doesn't mean more helpful answers. This needs an answer-quality check (LLM reviewer), not only perplexity.

## Problems on the way

| Run | Problem | Fix |
|---|---|---|
| Colab 1 | CPU runtime: "Torch not compiled with CUDA" | GPU check at the top of the notebook |
| Colab 2 | `warmup_ratio` removed in transformers v5 | `warmup_steps` = 3% of steps |
| Kaggle v1–v3 | New account not phone-verified: no GPU | User verified the phone |
| Kaggle v3 | 2× T4: DataParallel gathered 151k-vocab logits on GPU 0, out of memory | `CUDA_VISIBLE_DEVICES=0` |
| Kaggle v4 | 3 of 5 topics out of memory at batch 4 (13.9/14.5 GB) | batch 2 × accumulation 8 (same 16 per step) |
