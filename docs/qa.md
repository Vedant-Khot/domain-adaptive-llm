# Questions and answers

## Q: Have we built the LLM architecture from scratch?
**Yes for the architecture, no for the weights.** Attention, LayerNorm, GELU, FFN, the blocks, embeddings, the full model, the training loop and generation are all ours, in `llm_core/`. The tokenizer (`tiktoken`) and the starting weights (OpenAI GPT-2) are not ours. The movie-review classifier (`Implementation/app.py`) uses the book's package, not `llm_core`. See [architecture.md](architecture.md).

## Q: Colab or Kaggle?
**Kaggle.** Free T4/P100 with a known quota of 30 GPU hours a week, background runs that continue after closing the tab, and saved outputs. Colab is quicker for experimenting, but it disconnects and its limits are unclear.

## Q: Should I give Colab SSH access?
**No.** It isn't needed and would expose credentials. For Kaggle we use the official CLI and an API token kept in `~/.kaggle/`.

## Q: Is the small model the bottleneck? Will a bigger model keep basic English?
**Partly.** Bigger models forget less because they have more capacity to hold new knowledge without overwriting old knowledge. That's common, not guaranteed. Training choices matter just as much:

| Cause of forgetting | Effect |
|---|---|
| Learning rate too high | Large |
| Too many epochs | Large |
| No general text mixed in | Large |
| Small model (124M) | Medium |

A fair test is the same gentle recipe on 124M and on 355M (`gpt2-medium`), comparing general perplexity.

**Has it actually lost basic English?** Not yet confirmed. Research-paper tone is a hint, not proof. A model can switch its default style and still know English. In v5, "The weather today in London is good. But the weather has changed a lot…" is normal English before it switches to paper style. Ways to confirm:
- general perplexity on large varied text (WikiText)
- simple English prompts, comparing base and adapted ("The cat sat on the")
- grammar test pairs (BLiMP): does it prefer "The dogs are barking" over "The dogs is barking"?

## Q: What is perplexity?
It's built from **next-word probabilities**. At each position the model gives a probability to the actual next word:
```
"The patient was given ___"   model: aspirin 30%, a 20%, insulin 10% …   actual: insulin → 10%
```
- **Loss** = the average of −log(probability of the correct word)
- **Perplexity** = e^loss = how many words the model is effectively choosing between at each step.
  - 1 = always certain and correct; 24 = like picking among 24 equally likely words; 50,257 = random guessing over GPT-2's vocabulary.
- **Lower is better.** Medical 28.0 → 22.7 means it's less "surprised" by medical text.
- Limits: it measures prediction, not truth (low perplexity can still mean false facts). Only compare with the same tokenizer and the same test text.

## Q: Why is the "+44%" number noisy?
- **Small sample:** `the-verdict.txt` is about 5k tokens, so a few odd sentences move the average a lot. Another text might give +30% or +60%.
- **Not representative:** it's early-1900s literary fiction, not modern everyday English.
- **The direction is still reliable:** +44% is too large for noise to erase. The fact that it forgot stands; the exact size doesn't.
- **Better test:** the WikiText-103 test set (about 250k tokens): large, varied, modern standard English.

## Q: Should we focus on something narrow, like one disease, instead of broad medical?
Often **yes, for a small model**. Limited capacity goes deeper on one topic, the same data goes further, and evaluation is easier. Caveats: forgetting can be worse (so replay matters more), and it will sound expert without being factually reliable. Real Q&A needs instruction tuning. See [brainstorming.md](brainstorming.md#3-narrow-domain-one-disease-vs-broad-medical).

## Q: Why did the Kaggle runs fail at first?
- v1: `Temporary failure in name resolution` → no internet, because the account wasn't phone-verified.
- v2: sat in the GPU queue and was replaced by v3.
- v3: `HTTP 400` at about 10k abstracts → PubMed allows at most 9,999 results per search.
- Year-limited searches returned **book chapters** first (no `<Article>`), so 0 abstracts were parsed. Fixed with `medline[sb]`.

## Q: Why does the movie-review classifier give weak results?
It ran and answered, but called "Boring, badly acted and far too long" positive (0.57), with both scores near 50/50. Likely under-trained (not checked). It isn't part of the domain-adaptation work.
