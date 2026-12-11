# Architecture

## What we built from scratch

`llm_core/` is a decoder-only GPT (the GPT-2 architecture), written with plain PyTorch building blocks (`nn.Linear`, `nn.Embedding`, tensor math). It uses no ready-made transformer layers.

| Component | File | Built from scratch? |
|---|---|---|
| Multi-head causal self-attention (causal mask) | `llm_core/attention.py` | Yes |
| LayerNorm, GELU, FeedForward, Transformer block (Pre-LN) | `llm_core/transformer.py` | Yes |
| Token and positional embeddings | `llm_core/embeddings.py` | Yes |
| Full GPT model (blocks, final norm, LM head) | `llm_core/model.py` | Yes |
| Dataset and dataloader (sliding window) | `llm_core/data.py` | Yes |
| Training loop, loss, perplexity | `llm_core/train.py` | Yes |
| Generation (greedy, temperature, top-k, top-p) | `llm_core/generate.py` | Yes |
| Tokenizer | `tiktoken` GPT-2 BPE | **No** (OpenAI's) |
| Starting weights | `llm_core/load_gpt2.py` copies them from HF `transformers` | **No** (OpenAI's pretrained GPT-2) |
| Movie-review classifier | `Implementation/app.py` | **No.** It uses the book's `llms_from_scratch` package, not `llm_core` |

Accurate one-line description:
> We implemented the GPT-2 architecture from scratch, loaded OpenAI's pretrained weights into it, and continued pretraining on PubMed to adapt it to the medical domain.

Training a base model from scratch needs billions of tokens and GPU-weeks. That is out of reach on free Kaggle. Only the toy character-level model in `llm_from_scratch.ipynb` is trained from scratch.

## Why pretrained weights fit

The structure of `GPTModel` matches GPT-2 exactly: the same shapes, the same Pre-LN order, and `qkv_bias=True`. So every OpenAI weight tensor has a matching slot. **Any architecture change has to keep this match, or the weights become useless** (see [brainstorming.md](brainstorming.md#architecture-changes)).

## Config used

```python
GPT_CONFIG_124M + {"qkv_bias": True, "drop_rate": 0.0}
# gpt2:        emb_dim 768,  n_layers 12, n_heads 12  (124M)
# gpt2-medium: emb_dim 1024, n_layers 24, n_heads 16  (355M)
# context_length 1024; training windows are 256 tokens
```

## Data flow through the model

```
text → tiktoken BPE ids → tok_emb + pos_emb → 12 × [LN → causal MHA → +res → LN → FFN(GELU) → +res]
     → final LN → linear head → logits over 50,257 tokens → next-token cross-entropy
```
