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

## 4. Learning new things without losing English

The v5 tests showed two separate problems: a **style bias** (paper style everywhere, English intact) and **facts that didn't stick**.

### A. Protection (keep English)
| # | Technique | How | Cost | Effect |
|---|---|---|---|---|
| A1 | **Weight averaging (WiSE-FT)** | new = α·v5 + (1−α)·base, sweep α | No training | Recovers much of the general ability; **cheapest first try** |
| A2 | **Domain tag** | Prefix training text with `<medical>` | One retrain | Domain style only when the tag is present; targets the style bias |
| A3 | **Replay** | Mix 5–20% general text into training | Retrain + general data | The standard fix |
| A4 | **LoRA** | Freeze the base, train small added matrices | Retrain | Much less forgetting, a few MB per domain, can be switched off |
| A5 | **KL anchor to base** | Extra loss to stay close to base on general text | About 2× compute | Strong protection |
| A6 | **Freeze lower layers** | Train only the top blocks | One-line change | Grammar layers stay safe |

### B. Teaching (get knowledge in)
| # | Technique | Why |
|---|---|---|
| B1 | Plain-fact data (textbook, MedlinePlus, Wikipedia) | Abstracts present new findings; textbooks state settled facts |
| B2 | The same fact in many different wordings | Models need repetition to store a fact |
| B3 | Narrow topic | The same capacity goes deeper |
| B4 | Q&A instruction tuning | Teaches it to answer instead of writing an abstract |
| B5 | Bigger base model | More room for facts, less forgetting |
| B6 | **RAG** | Facts come from documents, so there's zero forgetting |

**Limit:** zero English loss while training the same weights isn't fully achievable. Only LoRA (adapter switched off) and RAG (no weight change) come close.

## 5. Proposed stack: base model + LoRA + RAG

| Base option | Size | Knows medicine | Uses retrieved context | Fits a T4 with LoRA | From scratch |
|---|---|---|---|---|---|
| GPT-2 small (current) | 124M | Barely | Poorly | Yes | Yes (`llm_core`) |
| GPT-2 medium | 355M | A little | Poorly | Yes | Yes |
| **Qwen3-0.6B (proposed)** | 0.6B | Much more | **Yes** | Yes | Book implementation in the repo |
| Qwen3-1.7B | 1.7B | More | Yes | Tight but OK | Same |

```
question → search the domain index (BM25 first) → top 3–5 docs → Qwen3 + domain LoRA → answer with sources
```

| Piece | Job |
|---|---|
| Base (Qwen3) | General English and reasoning, never changed |
| LoRA adapter | Domain behavior: vocabulary, answering from sources, "not in sources" |
| RAG index | Domain facts: current, inspectable, swappable |

`llm_core` GPT-2 stays as the learning and baseline model. Open questions: 0.6B or 1.7B? Final use (doctor Q&A / patient explanations / paper summaries)?

## 6. Automating the decision (requirements → recipe)

Two layers: **rules suggest** a recipe, **experiments confirm** it.

```
REQUIREMENTS → DECIDE (rules) → COLLECT → CLEAN → TRAIN 2–3 candidates → EVALUATE → PICK → REGISTER
```

### Layer 1: requirements form
| Input | Example |
|---|---|
| Final task | Q&A / summarize / classify / free text |
| Facts must be correct and current? | Yes / no |
| Amount of domain text | e.g. 5M tokens |
| Q&A pairs available? | Yes / no |
| GPU memory | 16 GB (Kaggle T4) |
| General English must stay intact? | Yes / no |
| Number of domains | 1 / many |
| Serving limits | e.g. CPU-only |

### Layer 1: decision rules
| If… | Then… |
|---|---|
| Facts must be correct or current | RAG on |
| RAG on | Base must follow context → Qwen3, not GPT-2 |
| GPU ≤ 16 GB | Base ≤ 1.7B, LoRA |
| English must stay intact, or many domains | LoRA, one adapter per domain |
| Q&A task + Q&A pairs | LoRA on Q&A data |
| Q&A task, no pairs | Generate pairs from documents, or RAG only |
| Domain text < 1M tokens | Skip adaptation, RAG only |
| CPU-only serving | Base ≤ 0.6B |
| Full training anyway | Low lr, 1 epoch, 10% replay |

Example output:
```
base: Qwen3-0.6B  method: LoRA (r=16)  RAG: on (BM25, top-5)
data: Q&A pairs + abstracts  lr: 2e-4  epochs: 1
```

### Layer 2: confirm by experiment
| Eval check | Status |
|---|---|
| Domain perplexity on unseen data | ✅ `evaluate.py` |
| General perplexity (forgetting) | ✅, needs larger text (WikiText) |
| Grammar pairs | Probe exists, expand it |
| Fact pairs (about 50) | To write |
| Q&A accuracy with and without RAG | To write |

**Picking:** apply the pass/fail targets in order (forgetting limit first), then best fact accuracy, then smallest model. Each result is logged automatically to `docs/experiments/vN.md` and `results.csv`.

### Options for the decide step
| Option | Pros | Cons |
|---|---|---|
| **Rule table (first)** | Transparent, explainable, free | Only as good as the rules |
| Rules + experiments | Evidence-backed | About 30–60 min of GPU per candidate (30 h/week budget) |
| Hyperparameter search (Optuna) | Tunes lr, rank, epochs | Many runs; only for the final recipe |
| LLM picks the recipe | Handles unusual cases | Less predictable; still needs the experiment check |

### Build order (when approved)
1. Rule table → `decide.py` (small)
2. **Eval suite** (most important: automatic picking depends on it)
3. Try 2 candidates and pick automatically

To agree on first: the requirements form fields, and pass/fail targets (proposed: general ppl rise under 10%, fact accuracy ≥ 80%, grammar ≥ 7/8).

## 7. LLM reviewer (Mistral API, Grok fallback)

An outside model reviews what rules and metrics can't judge.

```
REQUIREMENTS → DECIDE → [REVIEW recipe] → TRAIN → EVALUATE → [REVIEW results + judge answers] → PICK → REGISTER
```

| Review point | Job | Output |
|---|---|---|
| 1. Recipe review | Flag bad combinations (e.g. RAG with GPT-2) | approve / change + reason |
| **2. Answer judging (first)** | Score model answers against references: correct / partly / wrong / hallucinated | Fact accuracy %, the missing metric |
| 3. Results review | Does the conclusion follow from the metrics and samples? | Verdict + next experiment |
| 4. Docs check (optional) | Do `docs/experiments/vN.md` numbers match the logs? | Mismatches |

| | Primary | Fallback |
|---|---|---|
| Provider | Mistral API | xAI Grok API |
| When | Always first | Timeout, rate limit, 5xx, unusable output |
| Key | `MISTRAL_API_KEY` env var | `XAI_API_KEY` env var |
| Call | `requests` POST (no new SDK) | Same, OpenAI-compatible |

Rules: JSON output; **advisor, not boss** (hard targets stay in code; the reviewer can flag or block, never override a failed metric); cross-check a sample of judgments with the fallback model to detect judge bias; log every review; keys only in env vars or an ignored `.env`; send only public data. Private-domain data needs a separate decision.

## 8. Web interface

Reuse **Flask** (already used by `Implementation/app.py`): one server, plain HTML pages, no frontend framework.

| Page | What the user does |
|---|---|
| **Ask** | Ask a domain question → answer + source abstracts (RAG) + reviewer verdict (optional) |
| **New domain** | Fill the requirements form → see the rule-chosen recipe + reviewer comments → approve → launch the Kaggle run |
| **Runs** | Status of Kaggle runs (queued / running / done / error), log excerpts |
| **Results** | Table of all versions (ppl, forgetting, grammar, fact accuracy), link to each `vN` page, base vs adapted samples |

Constraints:
- **Serving the model:** Kaggle can't host a live web app. The Ask page runs the model on the local PC (Qwen3-0.6B on CPU is a few seconds per answer; this PC runs low on memory) or on a rented GPU/Space later.
- **Training stays on Kaggle**, launched from the UI through the existing CLI flow.
- **Secrets** (Kaggle, Mistral, xAI keys) stay server-side in env vars, never sent to the browser.
- **Single user, local** at first: no login. Exposing it on the internet would need auth.

## 9. Scope-driven flow (form → data → recipe → train → test)

Agreed 2026-12-13. The user picks a scope in a web form, and the system finds data, picks a recipe, trains and tests it.

```
1. FORM          user picks scope: disease, audience (patients/clinicians), task (Q&A, summaries…)
2. CHECK SCOPE   too broad (e.g. "all medicine")? unsafe core use (dosing, emergencies)? → suggest narrower
3. FIND DATA     Mistral proposes queries over KNOWN sources → code verifies each exists and counts its size
4. TEST SET      ~100 Q&A test questions + reference answers, built BEFORE training, excluded from training data
5. BASELINE      score base Qwen3 on the test set
6. RECIPE        rules pick the recipe (data size, GPU) → Mistral reviews it
7. APPROVE       user sees data, recipe and GPU-hour cost → clicks "Train"
8. TRAIN         Kaggle, LoRA
9. TEST          same test set + English checks (grammar, general ppl); Mistral judges answers
10. COMPARE      baseline vs trained → keep only if better → Results page
```

### Recommended scope size
One **disease** for one **audience** (e.g. "Type 2 diabetes, plain-English answers for patients"). It's deep enough for 0.6B to learn, has enough data, can be measured with about 100 questions, and each new disease reuses the recipe.

| Level | 0.6B learns it? | Measurable? |
|---|---|---|
| All medicine | ❌ | Hard |
| Specialty | ⚠️ | Medium |
| **One disease** | ✅ | ✅ |
| Sub-topic | ✅ | ✅ (narrow product) |

### Known data sources (no web search)
| Source | What | Check done by code |
|---|---|---|
| PubMed (E-utilities) | Research abstracts | Result count per query |
| MedlinePlus | Plain-language patient pages | Topic exists, page count |
| Hugging Face datasets (e.g. MedQuAD, PubMedQA) | Medical Q&A pairs | Dataset exists, size, **license** |

### Who does what
| Mistral (judgment) | Code (facts) |
|---|---|
| Suggest queries and sources for the scope | Run queries, count results, check licenses |
| Draft test questions and reference answers | Make sure test questions aren't in the training data |
| Review the recipe | Enforce hard rules (GPU limits, data-size thresholds) |
| Judge answers (correct / partly / wrong / hallucinated) | Perplexity, grammar pairs |

### Why these steps
- **Code verifies the data:** an LLM can invent dataset names; only real, counted sources are used.
- **Test set first, baseline before training:** without them there's no fair "did it improve?". Base Qwen3 may already be good enough.
- **User approval before training:** it spends Kaggle GPU hours (30 h/week).
- **Keep only if better:** training can make things worse (v4); never auto-replace a model.
