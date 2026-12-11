"""
Data processing and tokenization components for Large Language Models.

Covers:
1. Simple Character Tokenizer (intuitive, built-in)
2. BPE Tokenizer integration (via tiktoken, matching GPT-2/GPT-3)
3. Sliding-window Dataset with shifted input/target pairs:
      Input (x):  [t_0, t_1, t_2, ..., t_{k-1}]
      Target (y): [t_1, t_2, t_3, ..., t_k]
4. DataLoader builder with batching and shuffling.
"""

from typing import List, Tuple, Optional
import torch
from torch.utils.data import Dataset, DataLoader

try:
    import tiktoken
    TIKTOKEN_AVAILABLE = True
except ImportError:
    TIKTOKEN_AVAILABLE = False


class SimpleCharTokenizer:
    """
    A minimal character-level tokenizer.
    Helps understand vocabulary mapping (char -> int ID and int ID -> char)
    without byte-pair encoding overhead.
    """
    def __init__(self, text: str):
        
        self.chars = sorted(list(set(text)))
        self.vocab_size = len(self.chars)
        self.char_to_id = {ch: i for i, ch in enumerate(self.chars)}
        self.id_to_char = {i: ch for i, ch in enumerate(self.chars)}

    def encode(self, text: str) -> List[int]:
        return [self.char_to_id[c] for c in text if c in self.char_to_id] 

    def decode(self, ids: List[int]) -> str:
        return "".join([self.id_to_char[i] for i in ids if i in self.id_to_char])


def get_bpe_tokenizer(encoding_name: str = "gpt2"):
    """
    Returns OpenAI's Byte-Pair Encoding (BPE) tokenizer via tiktoken.
    Vocabulary size for GPT-2 is 50,257 tokens.
    """
    if not TIKTOKEN_AVAILABLE:
        raise ImportError("tiktoken is not installed. Run: pip install tiktoken")
    return tiktoken.get_encoding(encoding_name)


class GPTDataset(Dataset):
    """
    Dataset that extracts sliding-window sequences of length `max_length`.
    
    For causal language modeling, every input sequence x is paired with
    a target sequence y shifted forward by exactly 1 token:
        x = tokens[i     : i + max_length]
        y = tokens[i + 1 : i + max_length + 1]
    
    Args:
        token_ids: List of integer token IDs.
        max_length: Context window length (T).
        stride: Step size between consecutive chunks (stride < max_length gives overlap).
    """
    def __init__(self, token_ids: List[int], max_length: int, stride: int):
        self.input_ids = []
        self.target_ids = []

        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i : i + max_length]
            target_chunk = token_ids[i + 1 : i + max_length + 1]
            self.input_ids.append(torch.tensor(input_chunk, dtype=torch.long))
            self.target_ids.append(torch.tensor(target_chunk, dtype=torch.long))

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.input_ids[idx], self.target_ids[idx]


def create_dataloader(
    text: str,
    batch_size: int = 4,
    max_length: int = 256,
    stride: int = 128,
    shuffle: bool = True,
    drop_last: bool = True,
    num_workers: int = 0,
    tokenizer_name: str = "gpt2"
) -> DataLoader:
    """
    High-level convenience function to tokenize raw text and build a PyTorch DataLoader.
    """
    tokenizer = get_bpe_tokenizer(tokenizer_name)
    token_ids = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
    dataset = GPTDataset(token_ids, max_length=max_length, stride=stride)
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers
    )
    return dataloader
