# Next steps

> **Nothing here gets implemented until the user explicitly says so.**

## Pending decisions
1. Base model: **Qwen3-0.6B** (proposed) or 1.7B. `llm_core` GPT-2 stays as the baseline.
2. Final use: doctor/researcher Q&A, patient explanations, or paper summaries. This decides the LoRA data and the RAG documents.
3. Requirements-form fields and pass/fail targets for automated decisions ([brainstorming §6](brainstorming.md#6-automating-the-decision-requirements--recipe)).

## Agreed flow
Scope form → check scope → find data (known sources, verified) → test set → baseline → recipe → approve → train (LoRA) → test → keep only if better. See [brainstorming §9](brainstorming.md#9-scope-driven-flow-form--data--recipe--train--test).

Focus order (2026-12-13): **make the model itself good first** (Qwen3 base + LoRA on one disease), then RAG.

## Proposed order
1. **Weight averaging on v5** (A1): no training; measures how much forgetting can be undone instantly.
2. **Eval suite:** WikiText perplexity, about 50 fact pairs, expanded grammar pairs, Q&A accuracy.
3. **Rule table → `decide.py`** (requirements → recipe).
4. **Qwen3 + LoRA + RAG** first version for medical; compare with v5 using the eval suite.
5. Automated candidate runs (2 recipes) → pick → register.
6. Multi-domain pipeline: `files` source, one-command Kaggle run, `results.csv`.

## Success targets
| Metric | Target | v5 |
|---|---|---|
| Unseen domain perplexity change | −15% or better | −19% ✅ |
| General perplexity change | under +10% | +23% ❌ |
| Grammar pairs | ≥ 7/8 | 8/8 ✅ |
| Fact accuracy (≈50 pairs) | ≥ 80% | not measured |

## Open housekeeping
- Revoke and regenerate the Kaggle API token (it was pasted in chat).
- Near-duplicate removal is not done yet (exact duplicates only).
