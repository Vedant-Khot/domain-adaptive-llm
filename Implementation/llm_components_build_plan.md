# Building and Understanding Every Component of an LLM from Scratch

## Goal Description
Build an end-to-end, modular, readable Large Language Model (decoder-only autoregressive Transformer / GPT architecture) from first principles using pure PyTorch. The objective is not just to run code, but to provide an exact mathematical, structural, and intuitive understanding of each component with unit tests, tensor shape tracking, and interactive verification at every stage.

---

## Architecture Overview & Mental Model

```mermaid
flowchart TD
    subgraph DataPipeline ["1. Data Pipeline & Embeddings"]
        RawText["Raw Text String"] --> Tokenizer["BPE Tokenizer (tiktoken / custom)"]
        Tokenizer --> TokenIDs["Token IDs [batch, seq_len]"]
        TokenIDs --> WTE["Token Embedding Table (WTE)"]
        TokenIDs --> WPE["Positional Embedding Table (WPE)"]
        WTE --> Add["Sum: x = WTE + WPE [batch, seq_len, d_model]"]
        WPE --> Add
    end

    subgraph TransformerStack ["2. Transformer Block (repeated N times)"]
        Add --> BlockIn["Input Tensor x"]
        BlockIn --> LN1["LayerNorm 1"]
        LN1 --> MHA["Causal Multi-Head Self-Attention"]
        MHA --> Res1["Residual Add (+)"]
        BlockIn --> Res1
        Res1 --> LN2["LayerNorm 2"]
        LN2 --> FFN["Feed-Forward Network (GELU + 4*d_model)"]
        FFN --> Res2["Residual Add (+)"]
        Res1 --> Res2
    end

    subgraph OutputHead ["3. Output & Decoding"]
        Res2 --> FinalLN["Final LayerNorm"]
        FinalLN --> LMHead["Linear LM Head [d_model -> vocab_size]"]
        LMHead --> Logits["Logits [batch, seq_len, vocab_size]"]
        Logits --> Softmax["Softmax & Sampling (Temp / Top-k)"]
        Softmax --> NextToken["Next Token ID"]
    end
```

---

## User Review Required

> [!IMPORTANT]
> **Existing Codebase & Materials**:
> Your workspace already contains Sebastian Raschka's *Build a Large Language Model (from Scratch)* repository (`LLMs-from-scratch-main`), reference PDF, and an existing IMDb classifier fine-tuning script.
> 
> We propose creating a dedicated, clean, step-by-step package named `src/` (or `llm_core/`) with standalone modular scripts and interactive walkthrough notebooks/scripts so you can run, inspect, and test each component in isolation without confusion.

> [!NOTE]
> **Compute Considerations**:
> Environment detected: **PyTorch 2.8.0 on CPU**.
> All components will be built with configurable lightweight dimensions (e.g., $d_{\text{model}}=64 \text{ or } 128$, $n_{\text{heads}}=4$, $n_{\text{layers}}=2 \text{ to } 4$) so all forward passes, shape checks, loss computations, and toy pretraining runs execute in seconds on your CPU, while also supporting standard GPT-2-small ($124\text{M}$ params) configurations and weight loading.

---

## Open Questions

1. **Learning Path Preference**:
   - Would you prefer interactive Python scripts (with CLI runs and assertions), Jupyter notebooks (`.ipynb`), or both?
2. **Pretraining Corpus**:
   - Would you like to train the toy model on classic Shakespeare text (fast, fun, text is generated in seconds) or a short technical/instruction dataset?

---

## Proposed Roadmap & Modular Structure

We will implement each component in a modular directory structure under `llm_core/`:

```
d:\projects\llm\
├── llm_core/
│   ├── __init__.py
│   ├── data.py          # Tokenizer, Dataset, DataLoader, Sliding Window
│   ├── embeddings.py    # Token & Positional Embeddings
│   ├── attention.py     # Self-Attention, Causal Masking, Multi-Head Attention
│   ├── transformer.py   # LayerNorm, GELU/FFN, TransformerBlock
│   ├── model.py         # Full GPTModel, weight tying, parameter counting
│   ├── generate.py      # Greedy, Temperature, Top-k/Top-p generation
│   ├── train.py         # Loss, Perplexity, Pretraining loop
│   └── load_gpt2.py     # Loading official OpenAI GPT-2 weights
└── tests/
    ├── test_attention.py
    ├── test_components.py
    └── test_generation.py
```

---

## Detailed Component Breakdown

### 1. Tokenization & Data Pipeline (`llm_core/data.py`)
- **Theory & Mechanics**:
  - Why raw characters vs. words vs. Byte-Pair Encoding (BPE).
  - Out-of-vocabulary (OOV) problem resolution.
  - Converting characters/words to integers and tensors.
  - Creating causal language modeling input-target pairs:
    $$\text{input: } [x_1, x_2, \dots, x_{t}] \implies \text{target: } [x_2, x_3, \dots, x_{t+1}]$$
  - Batching with sliding window stride and context window length limitation.
- **Verification**: Run data loader, print sample $(x, y)$ decoded strings showing the 1-token shift.

---

### 2. Embeddings & Positional Encodings (`llm_core/embeddings.py`)
- **Theory & Mechanics**:
  - Token Embedding ($W_{te}$): Continuous vector representations of discrete tokens ($\mathbb{R}^{V \times d_{\text{model}}}$).
  - Positional Embedding ($W_{pe}$): Why self-attention is permutation-invariant without position signals.
  - Absolute learned positional embeddings (GPT-2 style) vs. Sinusoidal vs. Rotary Position Embeddings (RoPE).
  - Combining embeddings: $x = \text{TokenEmbed}(x) + \text{PosEmbed}(\text{pos})$.
- **Verification**: Assert output shape is `(batch_size, seq_len, d_model)` with numeric stability checks.

---

### 3. Attention Mechanisms (`llm_core/attention.py`)
- **Step 3A: Simple Self-Attention**:
  - Query ($Q$), Key ($K$), Value ($V$) concepts:
    $$\text{Attention}(Q, K, V) = \text{Softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right) V$$
  - Why scale by $\sqrt{d_k}$: Preventing softmax gradients from vanishing for large dot products.
- **Step 3B: Causal / Masked Self-Attention**:
  - Why autoregressive generation requires causal masking (upper triangle $-\infty$).
  - Softmax behavior over masked values ($e^{-\infty} = 0$).
- **Step 3C: Multi-Head Attention (MHA)**:
  - Splitting $d_{\text{model}}$ into $h$ heads ($d_k = d_{\text{model}} / h$).
  - Vectorized implementation: Single $W_q, W_k, W_v$ linear projection with tensor reshaping:
    `[batch, seq_len, d_model] -> [batch, num_heads, seq_len, head_dim]`.
  - Final output projection matrix $W_o$.
- **Verification**: Test causal mask ensures zero information leak from future tokens (gradient of loss at $t$ w.r.t token $t+k$ is exactly zero).

---

### 4. Transformer Block Components (`llm_core/transformer.py`)
- **Layer Normalization**:
  - Difference from Batch Normalization (normalizing across feature dimension, independent of batch size).
  - Learnable scale ($\gamma$) and shift ($\beta$) parameters.
- **GELU (Gaussian Error Linear Unit)**:
  - Why smooth non-linearities like GELU outperform standard ReLU in LLMs.
- **Feed-Forward Network (FFN)**:
  - Two-layer projection with expansion: $d_{\text{model}} \to 4 \times d_{\text{model}} \to d_{\text{model}}$.
- **Residual Connections & Pre-LN Architecture**:
  - Why modern transformers use Pre-LayerNorm ($x + \text{SubLayer}(\text{LN}(x))$) instead of Post-LayerNorm for gradient flow stability.
- **Verification**: Pass dummy tensors through single block, verify gradient flow and shape preservation.

---

### 5. Assembling the Full GPT Model (`llm_core/model.py`)
- **Model Topology**:
  - Input: Token IDs $[B, T]$.
  - Embedding -> Dropout -> $N \times$ TransformerBlock -> Final LayerNorm -> Linear LM Head.
  - Output: Logits $[B, T, V]$.
- **Parameter Calculation**:
  - Exact breakdown of parameters across embedding, attention heads, FFNs, and projections.
- **Verification**: Calculate total parameter count against theoretical formula.

---

### 6. Decoding & Generation Strategies (`llm_core/generate.py`)
- **Mechanics**:
  - Autoregressive loop: append sampled token, update context, truncate to `context_length`.
  - Greedy decoding ($\arg\max$).
  - Temperature scaling ($z / T$ before softmax): controlling randomness vs sharpness.
  - Top-$k$ filtering and Top-$p$ (nucleus) sampling.
- **Verification**: Generate text given an initial prompt under different temperature settings.

---

### 7. Training, Loss & Pretraining Loop (`llm_core/train.py`)
- **Loss Computation**:
  - Flattening logits `[B*T, V]` and targets `[B*T]` for Cross-Entropy Loss.
  - Perplexity metric: $\text{PPL} = \exp(\text{CrossEntropyLoss})$.
- **Training on Sample Text**:
  - A small corpus pretraining run showing loss steadily decreasing over epochs.

---

### 8. Loading Pretrained GPT-2 Weights (`llm_core/load_gpt2.py`)
- Map OpenAI's GPT-2 (124M) PyTorch/HuggingFace checkpoints directly into our custom-built classes.
- Prove architectural compatibility by generating coherent text using OpenAI's weights in our pure from-scratch model!

---

## Verification Plan

### Automated Tests
1. **Unit tests (`tests/test_components.py`)**:
   - Shape consistency for each module.
   - Causal masking test (ensures future tokens cannot affect past predictions).
   - Numerical equivalence between multi-head attention implementations.
2. **End-to-End Test (`tests/test_generation.py`)**:
   - Model initialization -> forward pass -> loss calculation -> backward pass -> generation step.

### Manual Verification
- Run a short interactive demonstration script that walks through each component, printing tensor shapes and intermediate values with descriptive annotations.
