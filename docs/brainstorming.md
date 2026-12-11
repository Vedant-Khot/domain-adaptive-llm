# Brainstorming

## 1. A pipeline for new domains

```
 domain name / sources
 1. COLLECT   → raw text (PubMed API, web pages, PDFs, own files, HF datasets)
 2. CLEAN     → dedupe, filter junk, split train/val
 3. BASELINE  → base model ppl on domain val + general val
 4. ADAPT     → continued pretraining (full or LoRA) on Kaggle GPU
 5. EVALUATE  → domain ppl down?  general ppl not up much?  samples
 6. REGISTER  → checkpoints/<domain>.pt + a row in results.csv
```

Ideas:
- **One config per domain** (e.g. `domains/legal.yaml`: source, prompt, epochs). No new code per domain. Skip YAML until there are 3+ domains; flags are enough before that.
- **Plug-in data sources**, each a function that returns documents: `pubmed` (done), `files` (txt/pdf/md folder), `hf_dataset`, `url_list`.
- **Catastrophic forgetting is the main risk.** Defenses: track general-text perplexity, and mix in 5–10% general text (replay).
- **One model or many?**

| Option | Pros | Cons |
|---|---|---|
| A. A full model per domain (current) | Simplest | 500–650 MB per domain |
| **B. A LoRA adapter per domain (chosen)** | A few MB each, swappable, less forgetting | Slightly lower quality |
| C. One model trained on domains in sequence | One file | Forgetting adds up |

- **One command:** `python pipeline.py --domain legal` prepares the data, pushes to Kaggle, pulls the checkpoint back, and appends a row to `results.csv`.
- **Later:** instruction tuning per domain (Q&A), because adaptation teaches style, not question answering.

Agreed build order: (1) `files` source and `--domain`, (2) general-text check, (3) LoRA option, (4) one-command Kaggle run and `results.csv`.

## 2. Architecture changes

**Rule:** the pretrained weights only work because our structure matches GPT-2 exactly.

```
Change the architecture
 ├─ A. Same shapes, different math  → weights load but no longer fit       → quality drops, retraining needed
 ├─ B. Different shapes             → weights don't load                   → train from scratch (not feasible)
 └─ C. Add on top, keep original    → weights load and still fit           → the practical route
```

### A. Same shapes, different math
| Change | Effect |
|---|---|
| GELU → ReLU | Loads; perplexity jumps (e.g. 34 → 100+); partly recoverable |
| LayerNorm → RMSNorm | Small to medium damage, mostly recoverable |
| Pre-LN → Post-LN | Gibberish; every layer gets inputs at the wrong scale |
| Remove the causal mask | Training loss near 0 (it sees future tokens), generation fails |

### B. Different shapes
| Change | Effect |
|---|---|
| 12 → 16 layers | 12 load, 4 start random; needs far more data |
| emb_dim 768 → 1024 | Nothing loads; from scratch needs billions of tokens |
| 12 → 16 heads at width 768 | Head size 48; shapes fit but heads are split wrongly, so it breaks like case A |
| Context 1024 → 2048 | No position embeddings past 1024 |

→ For a bigger model, use a bigger **pretrained** one (`gpt2-medium`). Don't grow the architecture yourself.

### C. Add-ons (the useful ones)
| Change | Effect |
|---|---|
| **LoRA** | Trains about 1% of parameters; slightly smaller gain, **less forgetting**, a few MB per domain |
| Adapter layers | Like LoRA, with a little extra latency |
| Freeze lower layers | Lower layers hold grammar, upper layers hold style; less forgetting |
| Extend tokenizer vocab | Whole-word domain tokens; new embeddings need training; worth it only for very jargon-heavy domains |
| Classification head | The movie-review classifier: same body, different output |

### Modern features
| Feature | In this project |
|---|---|
| RoPE, SwiGLU | Break GPT-2 weights; only with a new base model |
| KV cache | Safe, changes no weights, faster generation |
| Mixture of Experts | Needs pretraining from scratch, out of reach |
| **Switch base to Qwen3-0.6B** | The realistic way to a modern architecture; code exists in `LLMs-from-scratch-main/pkg/.../kv_cache/` |

Learning experiment idea: train `GPT_CONFIG_TOY` from scratch on PubMed several times, changing one thing each time (ReLU, RMSNorm, Post-LN, no mask), and compare loss curves.

## 3. Narrow domain (one disease) vs broad medical

| | Broad medical | Narrow (e.g. diabetes) |
|---|---|---|
| Depth per topic | Shallow | Deep |
| Learns | General style | Topic vocabulary, drugs, symptoms, typical findings |
| Forgetting risk | High | Possibly **higher** (narrower data pulls further away), so replay and gentle training matter more |
| Data | Plentiful | Still 100k+ diabetes abstracts in PubMed |
| Evaluation | Generic | Easy targeted checks ("Metformin is used to treat ___") |

- A small (124M) model has limited capacity, so a narrow focus uses it better.
- It will still **sound** expert without being factually reliable. Real question answering needs instruction tuning.
- It fits the pipeline: "diabetes", "cardiology" and so on can each be a domain, with one LoRA adapter per disease.
