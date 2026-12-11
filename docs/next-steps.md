# Next steps

> **Nothing here gets implemented until the user explicitly says so.**

## Suggested order

1. **Confirm forgetting properly** (is basic English really lost, or is it a style bias?)
   - WikiText-103 test perplexity, base vs adapted
   - simple English prompts, side by side
   - grammar test pairs (BLiMP-style accuracy)
2. **Reduce forgetting:** replay (mix 5–10% general text into training), and/or LoRA.
3. **Model size test:** the same recipe on `gpt2-medium` (355M) vs 124M, to see whether size reduces forgetting.
4. **Narrow domain test:** diabetes-only vs broad medical, both on the same unseen test.
5. **Build the multi-domain pipeline** (see [brainstorming.md](brainstorming.md#1-a-pipeline-for-new-domains)): `files` source, then the general-text check, then LoRA, then a one-command Kaggle run and `results.csv`.
6. Later: instruction tuning on domain Q&A.

## Success targets

| Metric | Target | v5 |
|---|---|---|
| Unseen domain perplexity change | −15% or better | −19% ✅ |
| General perplexity change | under +10% | +23% ❌ |

## Open housekeeping

- Revoke and regenerate the Kaggle API token. It was pasted in chat.
- Near-duplicate removal is not done yet (exact duplicates only).
