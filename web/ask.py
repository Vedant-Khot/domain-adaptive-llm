"""Ask backend: dynamic per-topic hybrid RAG (BM25 + dense embeddings) + LoRA-routed answer generation."""
import contextlib, math, os, re, sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")  # avoid triton requirement on Windows

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # so llm_core imports work when run as web/app.py
CORPUS = [ROOT / "kaggle_out_v5/data/medical/train.txt", ROOT / "kaggle_out_v5/data/medical/val.txt"]
CORPORA_DIR = ROOT / "kaggle_out_v5/corpora"
ADAPTERS = ROOT / "kaggle_out_v5/adapters"  # D20: <topic>/ holds peft files + topic.json {"keywords": [...]}
MODEL_ID = "Qwen/Qwen3-1.7B"
EMBED_MODEL_ID = "BAAI/bge-small-en-v1.5"
ROUTE_THRESHOLD = 0.48


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def chunk_doc(text, max_chars=1200, overlap=150):
    """Split long documents into overlapping chunks; keep short abstracts intact."""
    text = text.strip()
    if len(text) <= max_chars:
        return [text] if text else []
    chunks, start = [], 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        if end < len(text):
            space = text.rfind(" ", start + max_chars // 2, end)
            if space > start:
                end = space
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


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

    def score_top(self, query, k=3):
        scores = Counter()
        for t in set(tokenize(query)):
            ids = self.index.get(t, [])
            idf = math.log(1 + (len(self.docs) - len(ids) + 0.5) / (len(ids) + 0.5))
            for i in ids:
                tf = self.tfs[i][t]
                scores[i] += idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self.lens[i] / self.avg))
        return scores.most_common(k)

    def search(self, query, k=3):
        return [self.docs[i] for i, _ in self.score_top(query, k)]


@lru_cache(maxsize=1)
def _embedder():
    """Load dense embedding model (CUDA if available). Returns (encode_fn) or None if unavailable."""
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tok = AutoTokenizer.from_pretrained(EMBED_MODEL_ID)
        m = AutoModel.from_pretrained(EMBED_MODEL_ID, torch_dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()

        def encode(texts, batch_size=128):
            vecs = []
            with torch.no_grad():
                for i in range(0, len(texts), batch_size):
                    inp = tok(texts[i:i + batch_size], padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
                    out = m(**inp).last_hidden_state
                    mask = inp["attention_mask"].unsqueeze(-1).float()
                    pooled = (out.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                    vecs.append(torch.nn.functional.normalize(pooled, p=2, dim=1).cpu())
            return torch.cat(vecs, dim=0) if vecs else torch.empty((0, 384))

        return encode
    except Exception:
        return None


class HybridIndex:
    """Combines BM25 lexical matching with optional dense embedding cosine search via Reciprocal Rank Fusion."""

    def __init__(self, docs, embed_fn=None, cache_path=None):
        self.docs = docs
        self.bm25 = BM25(docs)
        self.embed_fn = embed_fn
        self.embs = self._load_or_build_embs(cache_path)

    def _load_or_build_embs(self, cache_path):
        if not self.docs or self.embed_fn is None:
            return None
        try:
            import torch
            if cache_path and cache_path.is_file():
                saved = torch.load(cache_path, map_location="cpu", weights_only=True)
                if isinstance(saved, dict) and saved.get("n") == len(self.docs) and isinstance(saved.get("embs"), torch.Tensor):
                    return saved["embs"]
            if not torch.cuda.is_available() and len(self.docs) > 2000:
                return None  # avoid blocking CPU for minutes; uses BM25 unless pre-cached
            embs = self.embed_fn(self.docs).half()
            if cache_path:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"n": len(self.docs), "embs": embs}, cache_path)
            return embs
        except Exception:
            return None

    def search(self, query, k=3):
        if not self.docs or not query.strip():
            return []
        cand_k = min(len(self.docs), max(k * 10, 30))
        bm25_hits = self.bm25.score_top(query, k=cand_k)
        if self.embs is None or self.embed_fn is None:
            return [self.docs[i] for i, _ in bm25_hits[:k]]
        try:
            import torch
            q_emb = self.embed_fn([query])[0].float()
            sims = self.embs.float() @ q_emb
            top_vals, top_idx = torch.topk(sims, cand_k)
            rrf = Counter()
            for rank, (idx, _) in enumerate(bm25_hits):
                rrf[idx] += 1.0 / (60 + rank)
            for rank, (idx, val) in enumerate(zip(top_idx.tolist(), top_vals.tolist())):
                if val > 0.25:
                    rrf[idx] += 1.0 / (60 + rank)
            return [self.docs[i] for i, _ in rrf.most_common(k)]
        except Exception:
            return [self.docs[i] for i, _ in bm25_hits[:k]]


def _load_chunks(paths):
    chunks = []
    for p in paths:
        if p.is_file():
            for d in p.read_text(encoding="utf-8").split("<|endoftext|>"):
                chunks.extend(chunk_doc(d))
    return chunks


@lru_cache(maxsize=1)
def index():
    chunks = _load_chunks(CORPUS)
    return HybridIndex(chunks, embed_fn=_embedder() if chunks else None, cache_path=CORPORA_DIR / "_general.pt")


def _topic_corpus_path(topic):
    p = CORPORA_DIR / f"{topic}.txt"
    if p.is_file():
        return p
    local_p = ROOT / "kaggle_out_v5/local_runs" / topic / "domain_data/train.txt"
    return local_p if local_p.is_file() else None


@lru_cache(maxsize=8)
def topic_index(topic):
    path = _topic_corpus_path(topic)
    if not path:
        return None
    chunks = _load_chunks([path])
    return HybridIndex(chunks, embed_fn=_embedder() if chunks else None, cache_path=CORPORA_DIR / f"{topic}.pt")


def search_sources(question, topic=None, k=3):
    """Retrieve up to k unique chunks from the active topic corpus (and general medical corpus for medical topics)."""
    if not question.strip():
        return []
    t_idx = topic_index(topic) if topic else None
    t_hits = t_idx.search(question, k=k) if t_idx else []
    if topic and topic_domain(topic) != "medical":
        return t_hits[:k]  # keep non-medical topics (e.g. finance) isolated from PubMed abstracts
    g_hits = index().search(question, k=k)
    merged, seen = [], set()
    # Interleave topic-specific hits first so trained domain knowledge leads, keeping general hits for breadth
    for i in range(max(len(t_hits), len(g_hits))):
        for pool in (t_hits, g_hits):
            if i < len(pool) and pool[i] not in seen:
                seen.add(pool[i])
                merged.append(pool[i])
                if len(merged) == k:
                    return merged
    return merged


def corpus_stats(topic=None):
    """Summary of indexed chunks for the /ask UI."""
    gen = len(index().docs)
    t_idx = topic_index(topic) if topic else None
    return {"general_chunks": gen, "topic_chunks": len(t_idx.docs) if t_idx else 0,
            "mode": "hybrid (BM25 + dense)" if index().embs is not None else "BM25"}


def clear_caches():
    index.cache_clear()
    topic_index.cache_clear()
    topic_profiles.cache_clear()
    topics.cache_clear()
    model.cache_clear()


@lru_cache(maxsize=1)
def topic_profiles():
    """Compatible adapters in ADAPTERS: {name: {'keywords': [...], 'description': str}}."""
    import json
    found = {}
    for f in sorted(ADAPTERS.glob("*/topic.json")):
        meta = json.loads(f.read_text(encoding="utf-8"))
        base = meta.get("base_model")
        cfg_file = f.parent / "adapter_config.json"
        if not base and cfg_file.is_file():
            base = json.loads(cfg_file.read_text(encoding="utf-8")).get("base_model_name_or_path")
        if base and base != MODEL_ID:
            continue  # skip adapters trained on a different base model (e.g. 0.6B)
        kws = [k.lower() for k in meta["keywords"]]
        desc = meta.get("description") or f"{f.parent.name.replace('_', ' ')}: {', '.join(kws)}"
        found[f.parent.name] = {"keywords": kws, "description": desc, "domain_type": meta.get("domain_type", "medical")}
    return found


def topic_domain(topic):
    return topic_profiles().get(topic, {}).get("domain_type", "medical") if topic else "medical"


@lru_cache(maxsize=1)
def topics():
    return {t: info["keywords"] for t, info in topic_profiles().items()}


def route_with_reason(question, semantic=True, threshold=ROUTE_THRESHOLD):
    """Return (topic, reason) where reason is 'keyword', 'semantic', or 'none'."""
    t_map = topics()
    if not t_map:
        return None, "none"
    words = " " + " ".join(tokenize(question)) + " "
    hits = {t: sum(f" {k} " in words for k in kws) for t, kws in t_map.items()}
    best = max(hits, key=hits.get, default=None)
    if best and hits[best]:
        return best, "keyword"
    if not semantic:
        return None, "none"
    embed_fn = _embedder()
    if embed_fn is None:
        return None, "none"
    try:
        profiles = topic_profiles()
        names = list(profiles)
        descs = [profiles[n]["description"] for n in names]
        vecs = embed_fn([question] + descs).float()
        sims = (vecs[1:] @ vecs[0]).tolist()
        best_idx = max(range(len(names)), key=sims.__getitem__)
        return (names[best_idx], "semantic") if sims[best_idx] >= threshold else (None, "none")
    except Exception:
        return None, "none"


def route(question, semantic=True, threshold=ROUTE_THRESHOLD):
    """Route by exact whole-word keyword match first, then semantic similarity via dense embeddings."""
    return route_with_reason(question, semantic=semantic, threshold=threshold)[0]


@lru_cache(maxsize=1)
def model():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = torch.float32
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    m = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=dtype).to(device)
    names = list(topics())
    if names:
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, str(ADAPTERS / names[0]), adapter_name=names[0])
        for n in names[1:]:
            m.load_adapter(str(ADAPTERS / n), adapter_name=n)
    return m.eval(), tok


def answer(question, sources, topic=None):
    import torch
    m, tok = model()
    if topic:
        m.set_adapter(topic)
    plain = m.disable_adapter() if (topic is None and hasattr(m, "disable_adapter")) else contextlib.nullcontext()
    numbered = "\n\n".join(f"[{i}] {s[:1500]}" for i, s in enumerate(sources, 1))
    is_med = topic_domain(topic) == "medical"
    sys_msg = (
        "You are a careful medical assistant. Answer briefly in plain English. "
        "Use the numbered PubMed abstracts only if relevant and cite them like [1]; ignore irrelevant ones without "
        "mentioning them. If none cover the question, answer from general medical knowledge and say so."
    ) if is_med else (
        "You are a helpful domain assistant. Answer clearly and concisely in plain English. "
        "Use the numbered reference documents only if relevant and cite them like [1]; ignore irrelevant ones without "
        "mentioning them. If none cover the question, answer from general knowledge and say so."
    )
    doc_label = "Abstracts" if is_med else "Documents"
    messages = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": f"{doc_label}:\n{numbered or '(none found)'}\n\nQuestion: {question}"},
    ]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = tok(prompt, return_tensors="pt").to(m.device)
    with torch.no_grad(), plain:
        out = m.generate(**ids, max_new_tokens=200, do_sample=False)
    return tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
