"""
Transformer Building Blocks for Large Language Models.

Covers:
1. LayerNorm:
   Normalizes activations across the embedding/feature dimension (dim=-1).
   Unlike BatchNorm, it computes statistics independently per sample and token,
   making it batch-size independent and ideal for sequence models.

2. GELU (Gaussian Error Linear Unit):
   Smooth, non-linear activation function used in GPT models.
   Probabilistically weights inputs by their value rather than hard thresholding at 0 like ReLU.

3. FeedForward (MLP block):
   Two-layer projection expanding the feature space by 4x:
   d_model -> 4 * d_model -> d_model

4. TransformerBlock:
   Combines LayerNorm, Causal MultiHeadAttention, and FeedForward with Pre-LN Residual Connections:
      x = x + Attention(LN_1(x))
      x = x + FeedForward(LN_2(x))
"""

import math
import torch
import torch.nn as nn
from .attention import MultiHeadAttention


class LayerNorm(nn.Module):
    """
    Layer Normalization across the feature dimension.
    
    Computes:
        y = (x - mean) / sqrt(var + eps) * scale + shift
    where scale (gamma) and shift (beta) are learnable parameters.
    """
    def __init__(self, emb_dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute mean and variance along the last dimension (features)
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift


class GELU(nn.Module):
    """
    Gaussian Error Linear Unit (GELU) with standard GPT-2 approximation:
        0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))
    """
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (
            0.5 * x * (1.0 + torch.tanh(
                math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))
            ))
        )


class FeedForward(nn.Module):
    """
    Two-layer Position-wise Feed-Forward Network.
    
    Expands representation dimension from emb_dim -> 4 * emb_dim,
    applies GELU non-linearity, and projects back to emb_dim.
    """
    def __init__(self, emb_dim: int, drop_rate: float = 0.0):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(emb_dim, 4 * emb_dim),
            GELU(),
            nn.Linear(4 * emb_dim, emb_dim),
            nn.Dropout(drop_rate),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class TransformerBlock(nn.Module):
    """
    A single GPT Transformer Block with Pre-LayerNorm and Residual Connections.
    
    Data Flow:
        Input x
          │
          ├──> LayerNorm ──> MultiHeadAttention ──> Dropout ──┐
          │                                                    │
          └───────────────────── (Residual Add) <─────────────┘
          │
          ├──> LayerNorm ──> FeedForward ───────> Dropout ──┐
          │                                                    │
          └───────────────────── (Residual Add) <─────────────┘
          │
        Output x
    """
    def __init__(
        self,
        emb_dim: int,
        context_length: int,
        n_heads: int,
        drop_rate: float = 0.0,
        qkv_bias: bool = False
    ):
        super().__init__()
        self.ln1 = LayerNorm(emb_dim)
        self.attn = MultiHeadAttention(
            d_in=emb_dim,
            d_out=emb_dim,
            context_length=context_length,
            num_heads=n_heads,
            drop_rate=drop_rate,
            qkv_bias=qkv_bias
        )
        self.ln2 = LayerNorm(emb_dim)
        self.ffn = FeedForward(emb_dim, drop_rate=drop_rate)
        self.drop_resid = nn.Dropout(drop_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-LN Causal Multi-Head Attention with Residual connection
        shortcut = x
        x = self.ln1(x)
        x = self.attn(x)
        x = self.drop_resid(x)
        x = x + shortcut  # First residual connection

        # Pre-LN Feed-Forward Network with Residual connection
        shortcut = x
        x = self.ln2(x)
        x = self.ffn(x)
        x = self.drop_resid(x)
        x = x + shortcut  # Second residual connection

        return x
