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
# D20: one LoRA adapter per topic: ADAPTERS/<topic>/ holds the peft files + topic.json {"keywords": [...]}
ADAPTERS = ROOT / "kaggle_out_v5/adapters"


@lru_cache(maxsize=1)
def topics():
    import json
    found = {}
    for f in sorted(ADAPTERS.glob("*/topic.json")):
        found[f.parent.name] = [k.lower() for k in json.loads(f.read_text(encoding="utf-8"))["keywords"]]
    return found


def route(question):
    """Topic whose keyword appears most often in the question, or None (base model)."""
    words = " " + " ".join(tokenize(question)) + " "
    hits = {t: sum(f" {k} " in words for k in kws) for t, kws in topics().items()}
    best = max(hits, key=hits.get, default=None)
    return best if best and hits[best] else None


@lru_cache(maxsize=1)
def model():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    m = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype="float32")  # float32: safest on CPU, ~2.4 GB
    names = list(topics())
    if names:
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, str(ADAPTERS / names[0]), adapter_name=names[0])
        for n in names[1:]:
            m.load_adapter(str(ADAPTERS / n), adapter_name=n)
    return m.eval(), tok


def answer(question, sources, topic=None):
    import contextlib, torch
    m, tok = model()
    if topic:
        m.set_adapter(topic)
    plain = m.disable_adapter() if (topic is None and hasattr(m, "disable_adapter")) else contextlib.nullcontext()
    numbered = "\n\n".join(f"[{i}] {s[:1500]}" for i, s in enumerate(sources, 1))
    messages = [
        {"role": "system", "content": "You are a careful medical assistant. Answer briefly in plain English. "
         "Use the numbered PubMed abstracts only if relevant and cite them like [1]; ignore irrelevant ones without "
         "mentioning them. If none cover the question, answer from general medical knowledge and say so."},
        {"role": "user", "content": f"Abstracts:\n{numbered or '(none found)'}\n\nQuestion: {question}"},
    ]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = tok(prompt, return_tensors="pt")
    with torch.no_grad(), plain:
        out = m.generate(**ids, max_new_tokens=200, do_sample=False)
    return tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
