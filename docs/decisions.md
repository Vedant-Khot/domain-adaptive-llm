# Decision log

| # | Decision | Why | Alternatives rejected |
|---|---|---|---|
| D1 | **Continued pretraining** of pretrained GPT-2 (not from scratch) | Pretraining from scratch needs billions of tokens and GPU-weeks. Continued pretraining reuses `train_model` with no new training code | Training from scratch; instruction tuning first |
| D2 | **Medical (PubMed)** as the first domain | Free API, plenty of clean text, the effect is easy to measure | Legal, code docs, own corpus |
| D3 | **Kaggle** for training, not Colab | 30 GPU hours a week with a known quota, runs continue in the background ("Save & Run All"), outputs are kept | Colab (unclear limits, disconnects), local (no strong GPU, low RAM) |
| D4 | Drive Kaggle through the **CLI** (`kernels push`) with code uploaded as a private **dataset** | `kernels push` uploads only one file, so the `llm_core/` folder has to go up as a dataset | Uploading the notebook by hand |
| D5 | Hold out **2015 abstracts** as the unseen test set | Validation from the same batch overstated the gain (−34% vs −12% real) | Same-distribution val only |
| D6 | **Spread data across 2000–2024**, `medline[sb]` filter | Fixes the narrow slice from one search. The MEDLINE filter avoids book chapters that the parser skipped | More abstracts from the same search |
| D7 | **1 epoch, lr 2e-5** | Less forgetting (+44% → +23%) | 2 epochs, lr 5e-5 |
| D8 | Run evaluation **on Kaggle** | The local PC hits low memory, and Claude Code stopped jobs | Local evaluation |
| D9 | Validate medical first, **then** build the multi-domain pipeline | Prove the approach works before generalizing it | Build the pipeline first |
| D10 | **No implementation without the user's explicit go-ahead** (from 2026-12-11) | The user wants to understand and decide first | – |
| D11 | Pipeline design: one config per domain, plug-in data sources, LoRA per domain, forgetting check (see [brainstorming.md](brainstorming.md)) | Each new domain should need a config, not new code | A full model copy per domain; one model trained on domains in sequence |
| D12 | Kept `LLMs-from-scratch-main/` when cleaning up | It has near-duplicate removal, LoRA and Qwen3 code to reuse | – |
| D13 | **Proposed** (not decided): base Qwen3-0.6B + LoRA + RAG | Qwen3 can use retrieved context and knows more medicine; LoRA protects English and supports many domains; RAG gives correct, current facts without retraining | Keep GPT-2 124M; full fine-tuning; training only, without retrieval |
| D14 | **Proposed:** automate recipe choice with rules + 2-candidate experiments | Writes down our reasoning and backs it with evidence; keeps GPU use low | Manual choice each time; large hyperparameter search |
| D15 | **Proposed:** LLM reviewer: Mistral API primary, xAI Grok fallback; answer judging first | Fact accuracy can't be measured by perplexity; a second provider gives availability and a bias cross-check | Rules/metrics only; human review only |
| D16 | **Proposed:** Flask web interface (Ask, New domain, Runs, Results) | Flask already used in the repo; no frontend framework needed for 4 pages | React/Next.js; CLI only |
| D17 | **Qwen3-0.6B replaces GPT-2 on the Ask page** (base model, not adapted yet) | GPT-2 continues text and can't answer from sources (the "throat burning" answer was about chest pain) | Keep v5 GPT-2 |
| D18 | Scope-driven flow; data discovery from **known sources only** (PubMed, MedlinePlus, HF datasets), verified by code | An LLM can invent dataset names; known sources are reliable and checkable | Mistral web search |
| D19 | Scope size: **one disease, one audience** (suggested: type 2 diabetes, patients; not decided yet) | Deep enough for 0.6B, measurable with ~100 questions, recipe reusable per disease | All medicine; specialty |
