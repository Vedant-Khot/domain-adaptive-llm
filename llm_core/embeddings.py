"""
Embeddings Component for Large Language Models.

Covers:
1. Token Embedding (WTE - Word Token Embeddings):
   Maps discrete integer token IDs in range [0, vocab_size-1] to d_model dimensional continuous vectors.
   Shape: (vocab_size, d_model)

2. Positional Embedding (WPE - Word Positional Embeddings):
   Injects sequential order information since Self-Attention is permutation-invariant.
   Shape: (context_length, d_model)

3. Combined Embedding:
   x = WTE(tokens) + WPE(positions)
   followed by Embedding Dropout.
"""

import torch
import torch.nn as nn


class GPTEmbeddings(nn.Module):
    """
    Combines Token Embeddings and Absolute Learned Positional Embeddings.
    
    Args:
        vocab_size: Total number of unique tokens in vocabulary.
        context_length: Maximum sequence length (context window) the model can process.
        emb_dim: Dimensionality of token and position vectors (d_model).
        drop_rate: Dropout probability applied to the summed embeddings.
    """
    def __init__(self, vocab_size: int, context_length: int, emb_dim: int, drop_rate: float = 0.0):
        super().__init__()
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.emb_dim = emb_dim

        # Token embedding lookup table: (vocab_size, emb_dim)
        self.tok_emb = nn.Embedding(vocab_size, emb_dim)

        # Learned absolute positional embedding table: (context_length, emb_dim)
        self.pos_emb = nn.Embedding(context_length, emb_dim)

        # Dropout layer
        self.drop = nn.Dropout(drop_rate)

    def forward(self, in_idx: torch.Tensor) -> torch.Tensor:
        """
        Args:
            in_idx: Tensor of token IDs of shape (batch_size, seq_len)
        Returns:
            Tensor of shape (batch_size, seq_len, emb_dim)
        """
        batch_size, seq_len = in_idx.shape
        if seq_len > self.context_length:
            raise ValueError(
                f"Sequence length {seq_len} exceeds maximum context length {self.context_length}."
            )

        # Token embeddings: (batch_size, seq_len) -> (batch_size, seq_len, emb_dim)
        tok_embeds = self.tok_emb(in_idx)

        # Position indices: [0, 1, 2, ..., seq_len - 1] on same device
        pos_idx = torch.arange(seq_len, device=in_idx.device)

        # Position embeddings: (seq_len) -> (seq_len, emb_dim)
        pos_embeds = self.pos_emb(pos_idx)

        # Sum token and positional embeddings (broadcasting over batch dimension):
        # (batch_size, seq_len, emb_dim) + (seq_len, emb_dim) -> (batch_size, seq_len, emb_dim)
        x = tok_embeds + pos_embeds
        return self.drop(x)
