"""
Full GPT Model Architecture.

Stacks:
1. GPTEmbeddings: Token and Positional Embeddings
2. TransformerBlocks: N layers of [Pre-LN -> Causal-MHA -> Add -> Pre-LN -> FFN -> Add]
3. Final LayerNorm: Stabilizes outputs before linear projection
4. Linear LM Head: Projects hidden vectors (emb_dim) to vocabulary space (vocab_size) to produce logits.

Output shape:
  Input: (batch_size, seq_len)
  Output: (batch_size, seq_len, vocab_size)
"""

from typing import Dict, Any
import torch
import torch.nn as nn
from .embeddings import GPTEmbeddings
from .transformer import TransformerBlock, LayerNorm


# Standard Configurations
GPT_CONFIG_124M: Dict[str, Any] = {
    "vocab_size": 50257,
    "context_length": 1024,
    "emb_dim": 768,
    "n_heads": 12,
    "n_layers": 12,
    "drop_rate": 0.1,
    "qkv_bias": False,
}

GPT_CONFIG_TOY: Dict[str, Any] = {
    "vocab_size": 50257,
    "context_length": 256,
    "emb_dim": 64,
    "n_heads": 4,
    "n_layers": 2,
    "drop_rate": 0.0,
    "qkv_bias": False,
}


class GPTModel(nn.Module):
    """
    Decoder-only Autoregressive Large Language Model (GPT Architecture).
    """
    def __init__(self, cfg: Dict[str, Any]):
        super().__init__()
        self.cfg = cfg

        # 1. Input Embeddings (Token + Position)
        self.embeddings = GPTEmbeddings(
            vocab_size=cfg["vocab_size"],
            context_length=cfg["context_length"],
            emb_dim=cfg["emb_dim"],
            drop_rate=cfg.get("drop_rate", 0.0)
        )

        # 2. Sequential stack of Transformer Blocks
        self.trf_blocks = nn.ModuleList([
            TransformerBlock(
                emb_dim=cfg["emb_dim"],
                context_length=cfg["context_length"],
                n_heads=cfg["n_heads"],
                drop_rate=cfg.get("drop_rate", 0.0),
                qkv_bias=cfg.get("qkv_bias", False)
            )
            for _ in range(cfg["n_layers"])
        ])

        # 3. Final Layer Normalization
        self.final_norm = LayerNorm(cfg["emb_dim"])

        # 4. Language Model Head (Projects hidden states to vocab logits)
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, in_idx: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the full LLM.
        
        Args:
            in_idx: Integer tensor of token IDs, shape (batch_size, seq_len)
        Returns:
            logits: Unnormalized log-probabilities, shape (batch_size, seq_len, vocab_size)
        """
        # Embeddings: (batch_size, seq_len) -> (batch_size, seq_len, emb_dim)
        x = self.embeddings(in_idx)

        # Pass through each Transformer block sequentially
        for block in self.trf_blocks:
            x = block(x)

        # Apply final layer normalization
        x = self.final_norm(x)

        # Project to vocabulary logits: (batch_size, seq_len, vocab_size)
        logits = self.out_head(x)
        return logits

    def count_parameters(self) -> Dict[str, int]:
        """
        Calculates total and trainable parameter counts.
        """
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}
