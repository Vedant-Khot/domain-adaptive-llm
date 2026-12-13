"""Ask backend: BM25 search over the domain abstracts + answer generation with the adapted model."""
import math, re, sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # so llm_core imports work when run as web/app.py
CORPUS = [ROOT / "kaggle_out_v5/data/medical/train.txt", ROOT / "kaggle_out_v5/data/medical/val.txt"]
CKPT = ROOT / "kaggle_out_v5/checkpoints/medical-gpt2.pt"


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs, self.k1, self.b = docs, k1, b
        self.tfs = [Counter(tokenize(d)) for d in docs]
        self.lens = [sum(tf.values()) for tf in self.tfs]
        self.avg = sum(self.lens) / max(len(docs), 1)
        self.index = {}  # term -> doc ids, so a query only scores docs that contain its words
        for i, tf in enumerate(self.tfs):
            for t in tf:
                self.index.setdefault(t, []).append(i)

    def search(self, query, k=3):
        scores = Counter()
        for t in set(tokenize(query)):
            ids = self.index.get(t, [])
            idf = math.log(1 + (len(self.docs) - len(ids) + 0.5) / (len(ids) + 0.5))
            for i in ids:
                tf = self.tfs[i][t]
                scores[i] += idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self.lens[i] / self.avg))
        return [self.docs[i] for i, _ in scores.most_common(k)]


@lru_cache(maxsize=1)
def index():
    docs = [d.strip() for p in CORPUS for d in p.read_text(encoding="utf-8").split("<|endoftext|>") if d.strip()]
    return BM25(docs)


@lru_cache(maxsize=1)
def model():
    import torch
    from llm_core.model import GPTModel, GPT_CONFIG_124M
    from llm_core.data import get_bpe_tokenizer
    m = GPTModel({**GPT_CONFIG_124M, "qkv_bias": True, "drop_rate": 0.0})
    m.load_state_dict(torch.load(CKPT, map_location="cpu"))  # full fine-tuned weights, no HF download needed
    return m.eval(), get_bpe_tokenizer()


def answer(question, sources):
    import torch
    from llm_core.generate import generate_text_sampling
    m, tok = model()
    # shortcut: GPT-2 continues text rather than following context; swap in Qwen3 + LoRA when built
    context = tok.decode(tok.encode(sources[0])[:600]) if sources else ""
    prompt = f"{context}\n\nQuestion: {question}\nAnswer:"
    ids = torch.tensor([tok.encode(prompt)])
    torch.manual_seed(0)
    out = generate_text_sampling(m, ids, 60, 1024, temperature=0.7, top_k=40)
    text = tok.decode(out[0, ids.shape[1]:].tolist())
    return re.split(r"<\|endoftext\|>|\n\n|Question:", text)[0].strip()
