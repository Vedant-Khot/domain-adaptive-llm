# Domain-Adaptive LLM: Project Docs

**New machine or new session? Start with [HANDOFF.md](HANDOFF.md).**

Goal: take a GPT-2 model, implemented from scratch in `llm_core/`, and adapt it to new domains by continued pretraining. Medical (PubMed) is the first domain.

| Doc | What's in it |
|---|---|
| [architecture.md](architecture.md) | What `llm_core` is, what was built from scratch and what wasn't, how weights load |
| [pipeline.md](pipeline.md) | Scripts, data flow, how to run locally and on Kaggle |
| [experiments.md](experiments.md) | Every training run with numbers, samples and conclusions |
| [decisions.md](decisions.md) | Decisions made and why (decision log) |
| [brainstorming.md](brainstorming.md) | Multi-domain pipeline design, architecture-change cases, narrow domains |
| [qa.md](qa.md) | Questions asked during the project and their answers |
| [glossary.md](glossary.md) | Key terms: perplexity, forgetting, LoRA, tokens, epochs… |
| [next-steps.md](next-steps.md) | Open questions and the agreed order of work |
| [research-topics.md](research-topics.md) | Controllable levers, LoRA-on-LoRA trade-offs, metrics guide, and 5 teammate research tracks |

## Current status (2026-12-11)

- The medical model (v5) beats base GPT-2 on unseen medical text by **−19% perplexity**.
- It still shows forgetting: **+23% perplexity** on general text (the target is under +10%).
- Nothing new gets implemented until the user gives the go-ahead (see [next-steps.md](next-steps.md)).
