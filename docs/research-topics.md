# Research Topics & Experimental Framework

> **Umbrella Title:** *Modular Domain Adaptation for Small Language Models: Combining Per-Topic LoRA, Two-Stage Q&A Tuning, and Hybrid RAG Without Catastrophic Forgetting*

This document outlines what can be varied around frozen base weights, the trade-offs of training LoRA on LoRA, how evaluation metrics work, and 5 structured research tracks for teammates using this repository.

---

## 1. What can you change when base weights are fixed?

When the base model (`Qwen/Qwen3-1.7B`) weights are frozen, system quality is governed by five controllable layers:

| Layer | Controllable variables | Effect on results | Where in repo |
|---|---|---|---|
| **A. Data & Curation** | Source mix (PubMed abstracts vs. MedlinePlus plain-English vs. Q&A pairs), year span, deduplication, page repetition, general replay mix (5–10%) | Controls domain knowledge vs. tone. Narrow or repeated data causes brochure parroting (`asthma` 5k with ×11 MedlinePlus); diverse, non-repeated data gave **−19.2% `answer_ppl`** on `asthma` 20k. | `prepare_pubmed.py`, `train_lora.py`, `web/uploads.py` |
| **B. Training Objective** | **CPT** (raw text completion) vs. **SFT** (chat Q&A with prompt tokens masked `-100`) vs. **Two-stage (`CPT → SFT`)** | CPT teaches domain vocabulary and concepts; SFT teaches how to answer questions directly and cite `[1]` sources instead of sounding like an abstract. | `train_lora.py` (`--sft`) |
| **C. LoRA Configuration** | Rank `r` (`8/16/32`), `lora_alpha`, target modules (Attention `q,k,v,o` vs. Attention + MLP `gate,up,down`), `lora_dropout` | Controls adapter capacity vs. overfitting. Adapting MLP projections helps store domain patterns; higher `r` increases capacity but risks memorizing small corpora. | `train_lora.py` (`LoraConfig`) |
| **D. Optimization** | Learning rate (`5e-5` to `2e-4`), epochs (`1` vs. `2–3`), context length (`256` vs. `512`), batch/accumulation, cosine warmup | Too high `lr` or too many epochs causes forgetting/overfitting; too few steps (`5k` docs ≈ 211 steps) under-adapts. | `train_lora.py` (`TrainingArguments`) |
| **E. Inference & RAG** | Retrieval (`BM25` vs. dense embeddings vs. `Hybrid RRF`), chunk size/overlap, `top-k`, per-topic vs. general corpus, routing threshold, decoding (`temperature`, `top-k/p`) | Directly improves factual grounding and citations with zero weight changes or forgetting risk. | `web/ask.py` |

*(Structural edits to the base transformer—such as `GELU → ReLU` or `LayerNorm → RMSNorm`—invalidate pretrained weights unless retrained; see [brainstorming.md](brainstorming.md).)*

---

## 2. Training LoRA on LoRA: Methods, Advantages & Disadvantages

Three ways to stack or compose LoRA adapters:
1. **Sequential / Continual LoRA:** Load base + LoRA A (`is_trainable=True`) and keep training on Dataset B (e.g., **Stage 1 CPT → Stage 2 SFT** via `train_lora.py --sft`).
2. **Merge-and-Stack:** Merge LoRA A into base weights (`merge_and_unload()`), then train a new LoRA B on top (e.g., *General Medical LoRA → Cardiology LoRA*).
3. **Post-hoc Merging (TIES / DARE / weighted average):** Train LoRA A and LoRA B independently from the same base and combine them at inference time.

| Advantages | Disadvantages |
|---|---|
| **Curriculum learning:** General medical adaptation first, then sub-topic or Q&A SFT formatting on top. | **Forgetting inside the LoRA:** Training sequentially on a *different* Topic B overwrites Topic A inside the small ~1.7% rank-16 subspace. |
| **Faster specialization** on narrow sub-topics sharing parent terminology. | **Capacity bottleneck:** A single `r=16` adapter degrades when overloaded with multiple unrelated domains. |
| **Multi-topic queries** (e.g., diabetes + hypertension) when adapters are merged. | **Serving overhead (Merge-and-Stack):** Mutating base weights breaks sharing one frozen base across independent adapters in VRAM. |
| | **Cross-topic evaluation burden:** Any sequential/merged change must be re-evaluated against **all** prior topics' test sets. |

---

## 3. Evaluation Methods, Testing & What the Metrics Mean

| Metric / Test | What it measures | How to interpret (and blind spots) |
|---|---|---|
| **Cross-Entropy Loss** | Average `-log P(correct_token)` during training/validation | **Lower is better.** Falling train loss + rising val loss signals **overfitting**. |
| **Perplexity (`PPL = e^loss`)** | Effective branching factor (equally likely next tokens per step) | **Lower is better** (`1.0` = deterministic). |
| **Domain `answer_ppl` / `val_ppl`** | PPL on **unseen** NIH MedQuAD answers (question tokens masked `-100`) or 10% held-out validation text | Measures whether adaptation improved target-answer prediction. **Blind spot:** measures likelihood of one reference phrasing, not factual accuracy or helpfulness. |
| **General `general_ppl`** | PPL on out-of-domain English ([the-verdict.txt](../data/general/the-verdict.txt) / WikiText) | Measures **catastrophic forgetting / style drift**. Keep rule: rise must be **≤ +10%**. |
| **Grammar Minimal Pairs** | Accuracy on grammatical vs. ungrammatical pairs (e.g., `8/8`) | Distinguishes **broken syntax** from **style bias** (GPT-2 v5 scored `8/8` grammar despite `+23%` general PPL). |
| **RAG Retrieval (`Recall@k`, `MRR`)** | Whether top-`k` retrieved chunks contain the answer evidence | Separates **retrieval misses** from **LLM generation errors**. |
| **End-to-End Judge (LLM / Human)** | Grading `/ask` answers on **Factuality**, **Citation Faithfulness** (`[1]..[3]`), and **Clarity** | Required because lower perplexity does not guarantee fewer hallucinations or patient-friendly tone. |

---

## 4. Framed Research Tracks for Teammates

### Track 1 — Corpus Diversity, Deduplication & Source Mixing
- **Research Question:** How do sample size (`5k` vs. `20k`), repetition, near-deduplication, and mixing clinical abstracts with patient-facing MedlinePlus text affect `answer_ppl`, `general_ppl`, and answer style?
- **Files:** `prepare_pubmed.py`, `train_lora.py`
- **Experiments:** `5k` vs. `20k` abstracts; MedlinePlus `×0` vs. `×1` vs. `×20`; exact vs. near-duplicate removal.

### Track 2 — Two-Stage Adaptation: CPT → Q&A SFT
- **Research Question:** Does following LoRA continued pretraining (CPT) with prompt-masked Q&A instruction tuning (`--sft`) eliminate abstract-style parroting and improve citation grounding without increasing general forgetting?
- **Files:** `train_lora.py` (`--sft`, `build_sft_pairs`, `encode_sft_examples`), `web/uploads.py`
- **Experiments:** Compare `Base` vs. `CPT-only` vs. `SFT-only` vs. `CPT → SFT` across `diabetes`, `asthma`, and `kidney_disease`.

### Track 3 — Per-Topic Routing vs. LoRA-on-LoRA / Adapter Merging
- **Research Question:** For multi-condition medical queries (e.g., diabetes + hypertension), how do sequential LoRA-on-LoRA and post-hoc merging (TIES/DARE) compare against isolated per-topic routing (`set_adapter`) in retention and accuracy?
- **Files:** `web/ask.py`, `train_lora.py`
- **Metrics:** Per-topic `answer_ppl` retention matrix, `general_ppl`, and multi-topic Q&A accuracy.

### Track 4 — Hybrid Per-Topic RAG & Semantic Routing
- **Research Question:** How much accuracy comes from parametric LoRA weights vs. non-parametric Hybrid RAG (`BM25` + `bge-small-en-v1.5` RRF) over per-topic corpora, and how well does semantic routing handle synonym/paraphrased queries?
- **Files:** `web/ask.py` (`HybridIndex`, `search_sources`, `route`)
- **Experiments:** Ablate `Base + BM25`, `Base + Hybrid RAG`, `LoRA only`, `LoRA + Hybrid RAG`, and keyword vs. semantic routing precision/recall.

### Track 5 — Evaluation Beyond Perplexity (Automated Faithfulness Gate)
- **Research Question:** Does MedQuAD `answer_ppl` correlate with actual clinical helpfulness and citation faithfulness on `/ask`, and can an LLM-as-a-judge gate ([web/llm.py](../web/llm.py)) reliably catch hallucinations across `0.6B` and `1.7B` models?
- **Files:** `web/llm.py`, `results.json`, `train_lora.py`
- **Experiments:** Score 50+ `/ask` responses across `Base` and `Adapted` models for correctness, `[1]..[3]` source faithfulness, and plain-English clarity.
