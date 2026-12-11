"""
Autoregressive Text Generation and Decoding Algorithms.

Covers:
1. Greedy Decoding:
   Always picks the token with the highest predicted probability (argmax).
   Deterministic, but can get stuck in repetitive loops.

2. Temperature Scaling:
   Controls the sharpness of the probability distribution:
      probs = softmax(logits / temperature)
   - T < 1.0: Sharper distribution, more deterministic and confident.
   - T = 1.0: Standard model probabilities.
   - T > 1.0: Flatter distribution, more diverse and creative tokens.

3. Top-k Filtering:
   Limits sampling to the top-k highest scoring tokens, setting the rest to -inf.
   Prevents low-probability tokens ("tail tokens") from being selected.

4. Top-p (Nucleus) Sampling:
   Sorts tokens by probability and keeps the smallest cumulative set exceeding threshold p.
   Dynamically adapts candidate pool size depending on model confidence.
"""

from typing import Optional
import torch
import torch.nn as nn


def generate_text_simple(
    model: nn.Module,
    idx: torch.Tensor,
    max_new_tokens: int,
    context_size: int
) -> torch.Tensor:
    """
    Greedy autoregressive generation.
    
    Args:
        model: GPTModel instance
        idx: Initial prompt token IDs of shape (batch_size, seq_len)
        max_new_tokens: Number of tokens to generate
        context_size: Context window length supported by model
    Returns:
        Tensor of shape (batch_size, seq_len + max_new_tokens)
    """
    model.eval()
    with torch.no_grad():
        for _ in range(max_new_tokens):
            # Crop to context window if length exceeds capacity
            idx_cond = idx[:, -context_size:]

            # Forward pass: (batch_size, seq_len, vocab_size)
            logits = model(idx_cond)

            # Focus only on the last token prediction: (batch_size, vocab_size)
            logits_last = logits[:, -1, :]

            # Greedy pick: index with maximum logit
            idx_next = torch.argmax(logits_last, dim=-1, keepdim=True)

            # Append new token to the sequence
            idx = torch.cat((idx, idx_next), dim=1)

    return idx


def generate_text_sampling(
    model: nn.Module,
    idx: torch.Tensor,
    max_new_tokens: int,
    context_size: int,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None
) -> torch.Tensor:
    """
    Autoregressive generation with Temperature scaling, Top-k, and Top-p sampling.
    """
    model.eval()
    with torch.no_grad():
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -context_size:]
            logits = model(idx_cond)
            logits_last = logits[:, -1, :]

            # 1. Temperature Scaling
            if temperature > 0:
                logits_last = logits_last / temperature
            else:
                # Temperature 0 behaves as greedy argmax
                idx_next = torch.argmax(logits_last, dim=-1, keepdim=True)
                idx = torch.cat((idx, idx_next), dim=1)
                continue

            # 2. Top-k Filtering
            if top_k is not None and top_k > 0:
                top_k_val = min(top_k, logits_last.size(-1))
                values, _ = torch.topk(logits_last, top_k_val)
                min_value = values[:, -1].unsqueeze(-1)
                logits_last = torch.where(
                    logits_last < min_value,
                    torch.tensor(float("-inf"), device=logits_last.device),
                    logits_last
                )

            # 3. Top-p (Nucleus) Filtering
            if top_p is not None and 0.0 < top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits_last, descending=True)
                cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)

                # Mask out tokens with cumulative prob above threshold
                sorted_indices_to_remove = cumulative_probs > top_p
                # Shift mask right so that the first token exceeding top_p is still kept
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = False

                indices_to_remove = sorted_indices_to_remove.scatter(
                    dim=1, index=sorted_indices, src=sorted_indices_to_remove
                )
                logits_last = logits_last.masked_fill(indices_to_remove, float("-inf"))

            # 4. Softmax to obtain probabilities
            probs = torch.softmax(logits_last, dim=-1)

            # 5. Multinomial sample
            idx_next = torch.multinomial(probs, num_samples=1)

            # Append to running sequence
            idx = torch.cat((idx, idx_next), dim=1)

    return idx
