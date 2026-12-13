"""Ask backend: BM25 search over the domain abstracts + answer generation with the adapted model."""
import math, re, sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # so llm_core imports work when run as web/app.py
CORPUS = [ROOT / "kaggle_out_v5/data/medical/train.txt", ROOT / "kaggle_out_v5/data/medical/val.txt"]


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


MODEL_ID = "Qwen/Qwen3-0.6B"


@lru_cache(maxsize=1)
def model():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    m = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype="float32")  # float32: safest on CPU, ~2.4 GB
    return m.eval(), tok


def answer(question, sources):
    import torch
    m, tok = model()
    numbered = "\n\n".join(f"[{i}] {s[:1500]}" for i, s in enumerate(sources, 1))
    messages = [
        {"role": "system", "content": "You are a careful medical assistant. Answer briefly in plain English. "
         "Use the numbered PubMed abstracts when relevant and cite them like [1]. If they don't cover the question, "
         "answer from general medical knowledge and say so. Do not list or describe the abstracts. Not medical advice."},
        {"role": "user", "content": f"Abstracts:\n{numbered or '(none found)'}\n\nQuestion: {question}"},
    ]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = tok(prompt, return_tensors="pt")
    with torch.no_grad():
        out = m.generate(**ids, max_new_tokens=200, do_sample=False)
    text = tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
    return strip_source_notes(text)


def strip_source_notes(text):
    # 0.6B ignores "don't list the abstracts" and writes "[1] <title>. No relevant information." lines
    return "\n".join(l for l in text.splitlines() if not re.match(r"\s*\[\d+\].*no relevant information", l, re.I)).strip()
