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
| D17 | Reviewer fallback is **Groq** (`openai/gpt-oss-120b`), not xAI Grok | The provided key was a Groq key (`gsk_`); Groq is fast, OpenAI-compatible and works | xAI Grok (needs a separate xAI key) |
| D18 | Phase 3 test set = **MedQuAD** Q&A for the disease; training = **PubMed only** | Different sources, so test answers can't leak into training; reference answers come from NIH | Mistral-written test questions (not available yet) |
| D19 | Reviewer order: **Groq first, Mistral fallback** (user's choice, 2026-12-13) | Groq works now and is fast; Mistral needs an API plan | Mistral first |
| D20 | Multiple domains = **one LoRA adapter per topic, routed per request** (`set_adapter`); fall back to base + RAG (user's choice, 2026-12-13) | Adapters are small (~20–40 MB); no interference, so each topic keeps its tested score; fits one job = one adapter. Merging related adapters may be tried later, checked against every topic's test set | Merge adapters into one (TIES/DARE); stack adapters together |
| D21 | Adapter library: **5 hand-picked topics** (type 2 diabetes, hypertension, asthma, depression, heart failure), trained on **Google Colab** (user's choice, 2026-12-13) | Common topics with plenty of PubMed abstracts and MedQuAD questions; Colab avoids the Kaggle queue | Demand-driven or MedQuAD-category topics; Kaggle; Modal GPU |
| D22 | Train page runs training on **Kaggle**, started from the website; progress from Kaggle's live log; topics from a fixed catalog; one run at a time (user's choice, 2026-12-14) | Free GPU; live logs give real step progress; catalog topics all have MedQuAD test questions | Modal GPU (about $0.60 per topic, simpler) |
