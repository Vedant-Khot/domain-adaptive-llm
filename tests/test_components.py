"""
Automated unit tests validating every LLM component from scratch.
"""

import math
import pytest
import torch
import torch.nn as nn

from llm_core.data import SimpleCharTokenizer, GPTDataset
from llm_core.embeddings import GPTEmbeddings
from llm_core.attention import CausalSelfAttention, MultiHeadAttention
from llm_core.transformer import LayerNorm, GELU, FeedForward, TransformerBlock
from llm_core.model import GPTModel, GPT_CONFIG_TOY
from llm_core.generate import generate_text_simple, generate_text_sampling
from llm_core.train import calc_loss_batch


def test_char_tokenizer():
    sample_text = "hello world! hello llm!"
    tok = SimpleCharTokenizer(sample_text)
    encoded = tok.encode("hello")
    decoded = tok.decode(encoded)
    assert decoded == "hello"
    assert tok.vocab_size == len(set(sample_text))


def test_dataset_target_shift():
    # Sequence of 10 tokens: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    tokens = list(range(10))
    ds = GPTDataset(tokens, max_length=4, stride=2)
    assert len(ds) == 3
    x, y = ds[0]
    # x should be [0, 1, 2, 3], y should be [1, 2, 3, 4]
    assert torch.equal(x, torch.tensor([0, 1, 2, 3]))
    assert torch.equal(y, torch.tensor([1, 2, 3, 4]))
    # Validate shifted target property
    assert torch.equal(x[1:], y[:-1])


def test_embeddings():
    vocab_size = 100
    context_len = 16
    emb_dim = 32
    emb = GPTEmbeddings(vocab_size, context_len, emb_dim)
    
    in_idx = torch.randint(0, vocab_size, (2, 8))
    out = emb(in_idx)
    assert out.shape == (2, 8, emb_dim)

    # Test exceeding context window raises ValueError
    overflow_idx = torch.randint(0, vocab_size, (2, 20))
    with pytest.raises(ValueError):
        emb(overflow_idx)


def test_causal_mask_mathematical_guarantee():
    """
    CRITICAL TEST:
    Mathematically verifies that future tokens CANNOT influence past tokens.
    If causal masking works correctly, the gradient of the loss at token t=0
    with respect to tokens at t > 0 must be EXACTLY ZERO.
    """
    context_len = 8
    emb_dim = 16
    mha = MultiHeadAttention(emb_dim, emb_dim, context_len, num_heads=4)
    mha.eval()

    # Input tensor requiring gradient
    x = torch.randn(1, 4, emb_dim, requires_grad=True)
    out = mha(x)

    # Loss computed ONLY from the first token's output (t = 0)
    loss = out[:, 0, :].sum()
    loss.backward()

    # The gradient for token 0 should exist (non-zero)
    assert x.grad[:, 0, :].abs().sum() > 0
    # The gradient for tokens 1, 2, 3 MUST be identically zero because of causal masking!
    assert torch.all(x.grad[:, 1:, :] == 0.0), "Information leaked from future tokens!"


def test_layernorm():
    emb_dim = 16
    ln = LayerNorm(emb_dim)
    x = torch.randn(2, 5, emb_dim) * 10 + 50
    out = ln(x)

    # Across feature dimension, mean should be ~0 and variance ~1
    mean = out.mean(dim=-1)
    var = out.var(dim=-1, unbiased=False)
    assert torch.allclose(mean, torch.zeros_like(mean), atol=1e-4)
    assert torch.allclose(var, torch.ones_like(var), atol=1e-3)


def test_feedforward():
    emb_dim = 32
    ffn = FeedForward(emb_dim)
    x = torch.randn(2, 6, emb_dim)
    out = ffn(x)
    assert out.shape == (2, 6, emb_dim)


def test_transformer_block():
    emb_dim = 32
    block = TransformerBlock(emb_dim=emb_dim, context_length=16, n_heads=4)
    x = torch.randn(2, 8, emb_dim)
    out = block(x)
    assert out.shape == (2, 8, emb_dim)


def test_gpt_model_forward():
    model = GPTModel(GPT_CONFIG_TOY)
    batch_size = 2
    seq_len = 10
    dummy_input = torch.randint(0, GPT_CONFIG_TOY["vocab_size"], (batch_size, seq_len))
    
    logits = model(dummy_input)
    assert logits.shape == (batch_size, seq_len, GPT_CONFIG_TOY["vocab_size"])

    param_info = model.count_parameters()
    assert param_info["total"] > 0
    assert param_info["trainable"] == param_info["total"]


def test_autoregressive_generation():
    model = GPTModel(GPT_CONFIG_TOY)
    start_tokens = torch.tensor([[10, 20, 30]])
    
    # Greedy generation
    out_greedy = generate_text_simple(
        model, start_tokens, max_new_tokens=5, context_size=GPT_CONFIG_TOY["context_length"]
    )
    assert out_greedy.shape == (1, 8)

    # Sampling generation with temperature, top-k, and top-p
    out_sampled = generate_text_sampling(
        model, start_tokens, max_new_tokens=5, context_size=GPT_CONFIG_TOY["context_length"],
        temperature=0.8, top_k=20, top_p=0.9
    )
    assert out_sampled.shape == (1, 8)


def test_loss_calculation():
    model = GPTModel(GPT_CONFIG_TOY)
    device = torch.device("cpu")
    input_batch = torch.randint(0, 1000, (2, 8))
    target_batch = torch.randint(0, 1000, (2, 8))

    loss = calc_loss_batch(input_batch, target_batch, model, device)
    assert loss.dim() == 0  # scalar
    assert not torch.isnan(loss)
    assert loss.item() > 0.0
