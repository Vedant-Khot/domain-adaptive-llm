"""Scope → verified data sources → rule-based recipe (flow steps 1, 3, 6). No LLM, no training here."""
import html, json, re, sys, urllib.parse, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
JOBS = ROOT / "jobs"

# shortcut: fixed candidate list; Mistral will propose candidates in phase 2, code still verifies them
HF_QA_CANDIDATES = ["keivalya/MedQuad-MedicalQnADataset", "qiaojin/PubMedQA"]
DOCS_CAP = 20000          # most docs fetched per source
TOKENS_PER_DOC = 300      # rough average for an abstract / topic page
T4_TOKENS_PER_SEC = 1500  # rough LoRA throughput for Qwen3-0.6B on a T4; refine after the first real run


def pubmed_count(disease, synonyms=()):
    import prepare_pubmed as p
    terms = " OR ".join(f'"{t}"[tiab]' for t in dict.fromkeys([disease, *synonyms]) if '"' not in t)
    q = f'({terms}) AND hasabstract[text] AND english[lang] AND medline[sb]'
    n = int(json.loads(p.get("esearch.fcgi", db="pubmed", term=q, retmax=0, retmode="json"))["esearchresult"]["count"])
    return {"source": "PubMed abstracts", "query": q, "count": n, "license": "NLM terms (abstracts: publisher copyright)", "ok": n > 0}


def medlineplus_count(disease):
    url = "https://wsearch.nlm.nih.gov/ws/query?" + urllib.parse.urlencode({"db": "healthTopics", "term": disease, "retmax": 5})
    x = urllib.request.urlopen(url, timeout=30).read().decode()
    n = int(re.search(r"<count>(\d+)</count>", x).group(1))
    titles = [re.sub(r"<[^>]+>", "", html.unescape(t)) for t in re.findall(r'<content name="title">(.*?)</content>', x)]
    return {"source": "MedlinePlus topics", "query": disease, "count": n, "license": "Public domain (NLM)",
            "ok": n > 0, "examples": titles[:3]}


def hf_dataset(repo_id):
    from huggingface_hub import HfApi
    try:
        info = HfApi().dataset_info(repo_id)
    except Exception:
        return {"source": f"HF {repo_id}", "query": repo_id, "count": None, "license": None, "ok": False}
    lic = (info.card_data or {}).get("license") if info.card_data else None
    lic = ", ".join(lic) if isinstance(lic, list) else lic
    return {"source": f"HF {repo_id}", "query": repo_id, "count": None, "license": lic or "not stated",
            "ok": True, "downloads": info.downloads}


def find_data(disease, audience, synonyms=()):
    found = [pubmed_count(disease, synonyms)]
    if audience == "patients":
        found.append(medlineplus_count(disease))
    found += [hf_dataset(d) for d in HF_QA_CANDIDATES]
    return found


def decide(scope, sources):
    """Hard rules from docs/brainstorming.md §6. Returns recipe + warnings."""
    warnings = []
    pubmed = next(s for s in sources if s["source"] == "PubMed abstracts")["count"]
    if pubmed > 200_000:
        warnings.append(f"Scope looks broad ({pubmed:,} abstracts). Consider a narrower disease or sub-topic.")
    if pubmed < 2_000:
        warnings.append(f"Little data ({pubmed:,} abstracts): training may not help; RAG only is recommended.")
    if any(s["ok"] and s["license"] in (None, "not stated") for s in sources):
        warnings.append("Some datasets state no license: check before training on them.")
    docs = min(pubmed, DOCS_CAP) + sum(min(s["count"] or 0, DOCS_CAP) for s in sources if s["source"] == "MedlinePlus topics")
    tokens = docs * TOKENS_PER_DOC
    return {
        "base": "Qwen/Qwen3-0.6B", "method": "LoRA (r=16, alpha=32)", "lr": 2e-4, "epochs": 1,
        "train_docs": docs, "train_tokens": tokens,
        "gpu_hours_estimate": round(tokens / T4_TOKENS_PER_SEC / 3600 + 0.3, 1),  # + setup/eval overhead
        "rag": "on (BM25, top 3)", "skip_training": pubmed < 2_000,
    }, warnings


def slug(disease, audience):
    return re.sub(r"[^a-z0-9]+", "-", f"{disease}-{audience}".lower()).strip("-")[:60]


def save_job(scope, sources, recipe, warnings, reviews=None):
    JOBS.mkdir(exist_ok=True)
    path = JOBS / f"{slug(scope['disease'], scope['audience'])}.json"
    path.write_text(json.dumps({"scope": scope, "sources": sources, "recipe": recipe, "warnings": warnings,
                                "reviews": reviews or {}, "status": "awaiting approval"}, indent=2, default=str), encoding="utf-8")
    return path
