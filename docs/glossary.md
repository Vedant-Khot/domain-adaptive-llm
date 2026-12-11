# Glossary

Key terms used in this project, in plain words, with how each one shows up here.

## Model and architecture

| Term | Meaning | In this project |
|---|---|---|
| **LLM (Large Language Model)** | A neural network trained to predict the next token of text | GPT-2 in `llm_core/` |
| **GPT (decoder-only transformer)** | An architecture that reads text left to right and predicts what comes next | `llm_core/model.py` |
| **Parameters / weights** | The numbers the model learns. More parameters means more capacity | GPT-2 small = 124M, medium = 355M |
| **Pretrained weights** | Weights already trained by someone else on huge data | OpenAI GPT-2, loaded by `load_gpt2.py` |
| **Checkpoint** | A saved file of model weights | `kaggle_out_v5/checkpoints/medical-gpt2.pt` |
| **Token** | A piece of text the model sees: a word or part of a word | "pembrolizumab" → about 4–5 tokens |
| **Tokenizer (BPE)** | Splits text into tokens. BPE = Byte Pair Encoding | `tiktoken` GPT-2 encoding, 50,257 tokens |
| **Vocabulary** | The full set of tokens the model knows | 50,257 for GPT-2 |
| **Embedding** | Turns each token id (and position) into a vector of numbers | `llm_core/embeddings.py` |
| **Attention** | Lets each token look at earlier tokens to decide what matters | `llm_core/attention.py` |
| **Causal mask** | Blocks attention to future tokens, so the model can't cheat | Removing it breaks generation |
| **Multi-head attention** | Several attention "views" in parallel | 12 heads in GPT-2 small |
| **LayerNorm** | Rescales values to keep training stable | Pre-LN: applied before attention and FFN |
| **GELU** | The activation function in the feed-forward layer | Swapping it for ReLU damages the pretrained weights |
| **Feed-forward network (FFN)** | A small two-layer network in each block | `llm_core/transformer.py` |
| **Transformer block** | LN → attention → residual → LN → FFN → residual | 12 blocks in GPT-2 small |
| **Context length** | The most tokens the model can see at once | 1024 max; we train on 256 |
| **LM head** | The final layer that turns vectors into scores over the vocabulary | Its outputs are called logits |
| **Logits** | Raw scores for each possible next token, before softmax | Softmax turns them into probabilities |

## Training

| Term | Meaning | In this project |
|---|---|---|
| **Pretraining** | Training from random weights on huge general text | Not done: too costly |
| **Continued pretraining / domain adaptation** | Taking a pretrained model and training more on domain text | Our main method (`adapt.py`) |
| **Fine-tuning** | Further training on a specific task or data | Adaptation is a form of it |
| **Instruction tuning** | Fine-tuning on question → answer pairs so the model follows requests | Future step |
| **Domain** | A field with its own language: medical, legal, code… | Medical (PubMed) |
| **Corpus** | The collection of training text | About 18k PubMed abstracts in v5 |
| **Epoch** | One full pass over the training data | v4: 2 epochs, v5: 1 epoch |
| **Batch** | Examples processed together in one step | batch 8 |
| **Learning rate (lr)** | How big each weight update is. Too high causes forgetting | v4 5e-5 → v5 2e-5 |
| **Optimizer (AdamW)** | The algorithm that updates the weights | AdamW, weight decay 0.1 |
| **Loss (cross-entropy)** | How wrong the next-token predictions are. Lower is better | Printed as "val loss" |
| **Train / validation / test split** | Train: learn from it. Val: monitor training. Test: final, never-seen check | Test = 2015 abstracts |
| **Overfitting** | Memorizing the training data instead of learning general patterns | v4: −34% on its own val but −12% on unseen |
| **Generalization** | Doing well on new, unseen data | v5: val 22.5 ≈ unseen 22.7 |
| **Data leakage** | Test data sneaking into training, which makes results look better than they are | Avoided by excluding 2015 from training |
| **Mixed precision** | Training with 16-bit numbers to save memory | Not used yet |
| **GPU / T4** | The hardware that makes training fast | Kaggle free T4 (16 GB) |

## Evaluation

| Term | Meaning | In this project |
|---|---|---|
| **Perplexity (ppl)** | e^loss. How many words the model is effectively choosing between at each step. **Lower is better** | Medical 28.0 → 22.7 |
| **Domain perplexity** | Perplexity on domain text | Measures how much it learned |
| **General perplexity** | Perplexity on normal text | Measures forgetting |
| **Held-out / unseen data** | Data never used in training | `data/medical_test/` (2015) |
| **Baseline** | The score before your change, to compare against | Base GPT-2 |
| **Sampling** | Generating text by picking tokens from probabilities | `generate_text_sampling` |
| **Temperature** | Randomness of sampling. Low = safe, high = creative | 0.8 |
| **Top-k / top-p** | Only sample from the k most likely tokens, or the smallest set adding up to probability p | top-k 40 |
| **Hallucination** | Confident but false output | "side effect of chemotherapy is transient death" |
| **WikiText** | A standard Wikipedia-based test set for general English | Planned forgetting check |
| **BLiMP** | Grammar test pairs (correct vs incorrect sentence) | Planned "did it forget English?" check |

## Forgetting and how to reduce it

| Term | Meaning | In this project |
|---|---|---|
| **Catastrophic forgetting** | Training on new data overwrites old knowledge, so the model gets worse at what it knew | General ppl +44% (v4), +23% (v5) |
| **Style bias / drift** | The model still knows English but **prefers** domain style | v5 "weather in London" sample: normal English, then paper text |
| **Replay** | Mixing some general text (5–10%) into domain training | Planned fix |
| **LoRA (Low-Rank Adaptation)** | Train small added matrices and freeze the original weights. Less forgetting, files of a few MB | Planned: one adapter per domain |
| **Adapter** | A small extra layer trained per task or domain | Alternative to LoRA |
| **Freezing layers** | Not updating some layers during training | Freeze lower (grammar) layers |
| **Model capacity** | How much a model can hold. More parameters usually means less forgetting | 124M vs 355M test planned |

## Tools and infrastructure

| Term | Meaning | In this project |
|---|---|---|
| **PubMed / NCBI E-utilities** | Biomedical paper database and its free API | `prepare_pubmed.py` |
| **MEDLINE (`medline[sb]`)** | The curated, peer-reviewed journal subset of PubMed | Filter that avoids book chapters |
| **Kaggle kernel** | A notebook or script run on Kaggle's GPUs | `vedant3khot/medical-gpt2-adapt` |
| **Kaggle dataset** | Files uploaded to Kaggle and attached to a kernel | `vedant3khot/llm-medical` (our code) |
| **Hugging Face (HF)** | A hub for models and datasets | Source of the GPT-2 weights |
| **Qwen3** | A modern open LLM family (RoPE, SwiGLU) | Possible future base model |
| **RoPE / SwiGLU** | Modern position encoding / activation | Incompatible with GPT-2 weights |
| **KV cache** | Reuses past attention results to speed up generation | Safe add-on, changes no weights |
