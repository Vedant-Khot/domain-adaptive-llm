"""
Loss Functions, Evaluation, and Pretraining Loops.

Covers:
1. Cross-Entropy Loss for Next-Token Prediction:
   Aligns logits of shape (B, T, V) with target labels of shape (B, T).
   Flattens both tensors across batch and time dimensions:
      logits:  (B * T, V)
      targets: (B * T)
   loss = CrossEntropy(logits, targets)

2. Perplexity Metric:
   Perplexity = exp(CrossEntropyLoss)
   Intuition: Average branching factor / number of equally probable words
   the model is choosing between at each step.

3. Complete Pretraining Loop:
   Standard PyTorch training pipeline with AdamW, evaluation, and logging.
"""

from typing import Dict, List, Tuple
import math
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def calc_loss_batch(input_batch: torch.Tensor, target_batch: torch.Tensor, model: nn.Module, device: torch.device) -> torch.Tensor:
    """
    Computes cross-entropy loss for a single batch.
    """
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)

    # Forward pass: (batch_size, seq_len, vocab_size)
    logits = model(input_batch)

    # Flatten for CrossEntropyLoss:
    # logits: (batch_size * seq_len, vocab_size)
    # targets: (batch_size * seq_len)
    loss = nn.functional.cross_entropy(
        logits.flatten(0, 1),
        target_batch.flatten()
    )
    return loss


def calc_loss_loader(data_loader: DataLoader, model: nn.Module, device: torch.device, num_batches: int = None) -> Tuple[float, float]:
    """
    Evaluates average loss and perplexity over a dataloader.
    """
    total_loss = 0.0
    if len(data_loader) == 0:
        return float("nan"), float("nan")

    if num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))

    model.eval()
    with torch.no_grad():
        for i, (input_batch, target_batch) in enumerate(data_loader):
            if i >= num_batches:
                break
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            total_loss += loss.item()

    avg_loss = total_loss / num_batches
    perplexity = math.exp(avg_loss) if avg_loss < 20 else float("inf")
    return avg_loss, perplexity


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    num_epochs: int,
    eval_freq: int = 1,
    eval_iter: int = 5
) -> Dict[str, List[float]]:
    """
    Pretraining loop tracking train/validation losses and perplexity.
    """
    train_losses, val_losses = [], []
    track_tokens_seen, tokens_seen = [], 0

    for epoch in range(num_epochs):
        model.train()
        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward()
            optimizer.step()
            tokens_seen += input_batch.numel()

        if (epoch + 1) % eval_freq == 0:
            train_loss, train_ppl = calc_loss_loader(train_loader, model, device, num_batches=eval_iter)
            val_loss, val_ppl = calc_loss_loader(val_loader, model, device, num_batches=eval_iter)
            train_losses.append(train_loss)
            val_losses.append(val_loss)
            track_tokens_seen.append(tokens_seen)

            print(
                f"Epoch {epoch + 1:02d}/{num_epochs:02d} | "
                f"Tokens: {tokens_seen:6d} | "
                f"Train Loss: {train_loss:.4f} (PPL: {train_ppl:.2f}) | "
                f"Val Loss: {val_loss:.4f} (PPL: {val_ppl:.2f})"
            )

    return {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "tokens_seen": track_tokens_seen
    }
