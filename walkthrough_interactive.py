"""
Interactive Educational Walkthrough: Understanding Every Component of an LLM.

Run this script directly in your terminal to see each component in action:
    python walkthrough_interactive.py

It provides step-by-step tensor tracking, mathematical intuition,
visual attention matrix printing, and a live toy pretraining demonstration!
"""

import sys
import torch
import torch.nn as nn

from llm_core.data import SimpleCharTokenizer, GPTDataset, get_bpe_tokenizer
from llm_core.embeddings import GPTEmbeddings
from llm_core.attention import CausalSelfAttention, MultiHeadAttention
from llm_core.transformer import LayerNorm, GELU, FeedForward, TransformerBlock
from llm_core.model import GPTModel, GPT_CONFIG_TOY
from llm_core.generate import generate_text_simple, generate_text_sampling
from llm_core.train import calc_loss_batch, train_model
from torch.utils.data import DataLoader


def section(title: str):
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def main():
    print("🚀 Starting LLM Component-by-Component Walkthrough...")

    # -------------------------------------------------------------
    # 1. TOKENIZATION
    # -------------------------------------------------------------
    section("1. Tokenization: Converting Raw Text into Numbers")
    sample_text = "Language models predict the next token."
    print(f"Sample Text: '{sample_text}'")

    # Character-level
    char_tok = SimpleCharTokenizer(sample_text)
    char_ids = char_tok.encode(sample_text[:15])
    print("\nA) Character Tokenizer:")
    print(f"   Vocabulary Size: {char_tok.vocab_size} unique characters")
    print(f"   Encoded '{sample_text[:15]}': {char_ids}")
    print(f"   Decoded: '{char_tok.decode(char_ids)}'")

    # BPE (GPT-2)
    bpe_tok = get_bpe_tokenizer("gpt2")
    bpe_ids = bpe_tok.encode(sample_text)
    print("\nB) Byte-Pair Encoding (BPE / GPT-2):")
    print(f"   Vocabulary Size: {bpe_tok.n_vocab:,} tokens")
    print(f"   Encoded '{sample_text}':\n   -> {bpe_ids}")
    print("   Token Breakdown:")
    for tid in bpe_ids:
        print(f"      ID {tid:5d} -> '{bpe_tok.decode([tid])}'")

    # -------------------------------------------------------------
    # 2. DATASET & SLIDING WINDOW
    # -------------------------------------------------------------
    section("2. Dataset & Sliding Window: Target Offset (x -> y)")
    corpus = "Large language models are trained on massive text corpora to predict next words."
    corpus_ids = bpe_tok.encode(corpus)
    max_len = 6
    dataset = GPTDataset(corpus_ids, max_length=max_len, stride=3)

    x, y = dataset[0]
    print(f"Input  x: {x.tolist()} -> '{bpe_tok.decode(x.tolist())}'")
    print(f"Target y: {y.tolist()} -> '{bpe_tok.decode(y.tolist())}'")
    print("Notice: Target is shifted right by exactly 1 token! For every token in x, y is the answer.")

    # -------------------------------------------------------------
    # 3. EMBEDDINGS (TOKEN + POSITIONAL)
    # -------------------------------------------------------------
    section("3. Embeddings: Giving Vectors to Words and Positions")
    vocab_size = 50257
    context_length = 256
    emb_dim = 64  # for demonstration

    emb_layer = GPTEmbeddings(vocab_size, context_length, emb_dim)
    input_batch = x.unsqueeze(0)  # Shape: (1, 6)
    emb_out = emb_layer(input_batch)

    print(f"Input Tokens Shape:     {tuple(input_batch.shape)} (batch_size=1, seq_len=6)")
    print(f"Embedded Tensor Shape:  {tuple(emb_out.shape)} (batch_size=1, seq_len=6, emb_dim=64)")
    print("Formula: x = TokenEmbedding(tokens) + PositionalEmbedding(positions)")

    # -------------------------------------------------------------
    # 4. CAUSAL SELF-ATTENTION
    # -------------------------------------------------------------
    section("4. Attention: Query, Key, Value & The Causal Mask")
    print("Attention(Q, K, V) = Softmax( (Q @ K^T) / sqrt(d_k) + Mask ) @ V\n")

    single_attn = CausalSelfAttention(d_in=emb_dim, d_out=emb_dim, context_length=context_length)
    single_attn.eval()

    with torch.no_grad():
        # Compute manually to inspect the attention matrix
        queries = single_attn.W_query(emb_out)
        keys = single_attn.W_key(emb_out)
        scores = queries @ keys.transpose(1, 2) / (emb_dim ** 0.5)
        masked_scores = scores.masked_fill(single_attn.mask[:6, :6], float("-inf"))
        attn_matrix = torch.softmax(masked_scores, dim=-1)[0]

    print("Causal Attention Weights Matrix [6 x 6]:")
    print("(Row = Current Token, Column = Candidate Token attended to)\n")
    tokens_decoded = [bpe_tok.decode([tid]).strip() for tid in x.tolist()]
    header = "       " + "".join([f"{t[:6]:>8}" for t in tokens_decoded])
    print(header)
    for i, row in enumerate(attn_matrix):
        row_str = f"{tokens_decoded[i][:6]:>6}: " + "".join([f"{val.item():8.3f}" for val in row])
        print(row_str)
    print("\nObserve: Upper-right triangle is strictly 0.000! Tokens cannot look into the future.")

    # -------------------------------------------------------------
    # 5. MULTI-HEAD ATTENTION
    # -------------------------------------------------------------
    section("5. Multi-Head Attention: Parallel Representation Subspaces")
    num_heads = 4
    head_dim = emb_dim // num_heads
    print(f"Splitting emb_dim ({emb_dim}) into {num_heads} heads of dimension {head_dim} each.")
    mha = MultiHeadAttention(d_in=emb_dim, d_out=emb_dim, context_length=context_length, num_heads=num_heads)
    mha_out = mha(emb_out)
    print(f"MultiHeadAttention Output Shape: {tuple(mha_out.shape)} (preserves shape)")

    # -------------------------------------------------------------
    # 6. TRANSFORMER BLOCK (LAYERNORM, GELU, FFN, RESIDUALS)
    # -------------------------------------------------------------
    section("6. Transformer Block: Pre-LN, FFN Expansion, and Residuals")
    block = TransformerBlock(emb_dim=emb_dim, context_length=context_length, n_heads=num_heads)
    block_out = block(emb_out)
    print(f"Input Shape:  {tuple(emb_out.shape)}")
    print(f"Output Shape: {tuple(block_out.shape)}")
    print("Residual flow: x = x + Attention(LN(x)); x = x + FFN(LN(x))")

    # -------------------------------------------------------------
    # 7. FULL GPT MODEL & PARAMETER COUNTING
    # -------------------------------------------------------------
    section("7. Full GPT Model Architecture")
    model = GPTModel(GPT_CONFIG_TOY)
    params = model.count_parameters()
    print("Toy GPT Configuration:")
    for k, v in GPT_CONFIG_TOY.items():
        print(f"  - {k}: {v}")
    print(f"\nTotal Parameters: {params['total']:,}")

    # Forward pass
    logits = model(input_batch)
    print(f"Logits Shape: {tuple(logits.shape)} (batch=1, seq_len=6, vocab=50257)")

    # -------------------------------------------------------------
    # 8. AUTOREGRESSIVE GENERATION DEMO
    # -------------------------------------------------------------
    section("8. Autoregressive Text Generation")
    prompt = "Large language"
    prompt_ids = torch.tensor([bpe_tok.encode(prompt)])
    print(f"Prompt: '{prompt}' (Token IDs: {prompt_ids.tolist()})")

    gen_greedy = generate_text_simple(model, prompt_ids, max_new_tokens=6, context_size=256)
    print(f"Generated (Untrained Model, Greedy): '{bpe_tok.decode(gen_greedy[0].tolist())}'")

    # -------------------------------------------------------------
    # 9. MINI PRETRAINING DEMONSTRATION
    # -------------------------------------------------------------
    section("9. Mini Pretraining Demonstration (Loss & Perplexity)")
    print("Training on small repeated corpus to demonstrate loss reduction...")
    training_text = (
        "Large language models generate text by predicting the next token. "
        "Attention allows every token to attend to past tokens. "
        "Transformers are trained by minimizing cross-entropy loss."
    ) * 15

    train_tokens = bpe_tok.encode(training_text)
    train_ds = GPTDataset(train_tokens, max_length=16, stride=8)
    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    device = torch.device("cpu")
    model.to(device)

    print(f"Dataset has {len(train_ds)} chunks of 16 tokens each.")
    train_model(
        model=model,
        train_loader=train_loader,
        val_loader=train_loader,
        optimizer=optimizer,
        device=device,
        num_epochs=8,
        eval_freq=2,
        eval_iter=len(train_loader)
    )

    gen_after = generate_text_sampling(
        model, prompt_ids, max_new_tokens=10, context_size=256, temperature=0.7, top_k=10
    )
    print(f"\nPrompt: '{prompt}'")
    print(f"Generated after training: '{bpe_tok.decode(gen_after[0].tolist())}'")
    print("\n✅ All LLM components successfully demonstrated and verified!")


if __name__ == "__main__":
    main()
