"""
llm_core: A modular, educational, and production-clean implementation
of an autoregressive decoder-only Large Language Model (GPT architecture)
built from first principles in PyTorch.
"""

from .data import GPTDataset, create_dataloader
from .embeddings import GPTEmbeddings
from .attention import MultiHeadAttention, CausalSelfAttention
from .transformer import LayerNorm, GELU, FeedForward, TransformerBlock
from .model import GPTModel
from .generate import generate_text_simple, generate_text_sampling

__all__ = [
    "GPTDataset",
    "create_dataloader",
    "GPTEmbeddings",
    "MultiHeadAttention",
    "CausalSelfAttention",
    "LayerNorm",
    "GELU",
    "FeedForward",
    "TransformerBlock",
    "GPTModel",
    "generate_text_simple",
    "generate_text_sampling",
]
