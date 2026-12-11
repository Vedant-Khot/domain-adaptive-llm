"""
Attention Mechanisms for Large Language Models.

Covers:
1. Scaled Dot-Product Attention:
   Attention(Q, K, V) = Softmax( (Q K^T) / sqrt(d_k) ) * V

   - Query (Q): What the current token is seeking.
   - Key (K): What each candidate token offers.
   - Value (V): The actual information payload transferred.
   - 1 / sqrt(d_k): Prevents dot products from exploding in high dimensions,
     which would saturate the softmax and cause vanishing gradients.

2. Causal Masking:
   In autoregressive generation, token at index t must NOT attend to tokens at t+1, t+2, ...
   We apply an upper-triangular mask setting future attention scores to -infinity
   before softmax (since exp(-inf) = 0).

3. Multi-Head Attention (MHA):
   Splits d_model into num_heads subspaces of dimension head_dim = d_model / num_heads.
   Allows the model to jointly attend to information from different representation subspaces
   at different positions (e.g. syntax, semantics, coreference).
"""

import math
import torch
import torch.nn as nn


class CausalSelfAttention(nn.Module):
    """
    Single-Head Causal Self-Attention.
    Ideal for step-by-step mathematical inspection.
    """
    def __init__(self, d_in: int, d_out: int, context_length: int, drop_rate: float = 0.0, qkv_bias: bool = False):
        super().__init__()
        self.d_out = d_out
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.dropout = nn.Dropout(drop_rate)

        # Causal mask: upper-triangular matrix of 1s above main diagonal (diagonal=1)
        # Registered as buffer so it moves with the model device but has no trainable parameters.
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(context_length, context_length), diagonal=1).bool()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch_size, seq_len, d_in)
        b, num_tokens, _ = x.shape

        queries = self.W_query(x)  # (b, num_tokens, d_out)
        keys = self.W_key(x)        # (b, num_tokens, d_out)
        values = self.W_value(x)    # (b, num_tokens, d_out)

        # Compute raw attention scores: Q @ K^T -> (b, num_tokens, num_tokens)
        attn_scores = queries @ keys.transpose(1, 2)

        # Apply causal mask: replace upper triangle with -infinity
        attn_scores = attn_scores.masked_fill(self.mask[:num_tokens, :num_tokens], float("-inf"))

        # Scale by sqrt(d_k) and apply softmax across the last dimension (keys)
        attn_weights = torch.softmax(attn_scores / math.sqrt(self.d_out), dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Weighted combination of values: (b, num_tokens, num_tokens) @ (b, num_tokens, d_out)
        context_vec = attn_weights @ values  # (b, num_tokens, d_out)
        return context_vec


class MultiHeadAttention(nn.Module):
    """
    Vectorized Multi-Head Causal Self-Attention.
    
    Efficient batched implementation matching GPT-2 architecture:
    - Performs Q, K, V projections for all heads in parallel using linear layers.
    - Reshapes tensors to (batch_size, num_heads, seq_len, head_dim).
    - Computes scaled dot-product attention in parallel across all heads.
    - Applies causal mask to prevent future token leakage.
    - Concatenates head outputs and projects through an output linear layer W_o.
    """
    def __init__(
        self,
        d_in: int,
        d_out: int,
        context_length: int,
        num_heads: int,
        drop_rate: float = 0.0,
        qkv_bias: bool = False
    ):
        super().__init__()
        assert d_out % num_heads == 0, f"d_out ({d_out}) must be divisible by num_heads ({num_heads})"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads

        # Linear projections for Q, K, V
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

        # Final output projection layer to blend multi-head representations
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(drop_rate)

        # Register causal mask buffer: True values indicate future positions to be masked out
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(context_length, context_length), diagonal=1).bool()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape

        # 1. Linear projections
        # (b, seq_len, d_in) -> (b, seq_len, d_out)
        q = self.W_query(x)
        k = self.W_key(x)
        v = self.W_value(x)

        # 2. Reshape into multi-head format:
        # (b, seq_len, d_out) -> (b, seq_len, num_heads, head_dim) -> (b, num_heads, seq_len, head_dim)
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # 3. Scaled dot-product attention per head:
        # q @ k^T: (b, num_heads, seq_len, head_dim) @ (b, num_heads, head_dim, seq_len)
        # -> (b, num_heads, seq_len, seq_len)
        attn_scores = q @ k.transpose(-2, -1)

        # 4. Apply causal mask
        attn_scores = attn_scores.masked_fill(
            self.mask[:seq_len, :seq_len], float("-inf")
        )

        # 5. Softmax & Dropout
        attn_weights = torch.softmax(attn_scores / math.sqrt(self.head_dim), dim=-1)
        attn_weights = self.dropout(attn_weights)

        # 6. Aggregate values:
        # (b, num_heads, seq_len, seq_len) @ (b, num_heads, seq_len, head_dim)
        # -> (b, num_heads, seq_len, head_dim)
        context = attn_weights @ v

        # 7. Concatenate heads back into (b, seq_len, d_out)
        # Transpose back: (b, seq_len, num_heads, head_dim) -> contiguous -> view (b, seq_len, d_out)
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_out)

        # 8. Output projection
        return self.dropout(self.out_proj(context))
