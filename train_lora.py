"""LoRA continued pretraining (+ optional Stage 2 Q&A SFT) of Qwen3-1.7B on selected domain data.

Test set: MedQuAD Q&A about the topic when >= 10 matching questions exist; otherwise a 10% held-out validation split.
Metrics (lower is better):
  answer_ppl   perplexity on MedQuAD reference answers (or held-out validation text when <10 MedQuAD matches)
  general_ppl  perplexity on general English (forgetting check)
Outputs: <out>/adapter/ (LoRA weights + topic.json), <out>/corpus.txt, <out>/metrics.json
"""
import argparse, html, json, math, os, random, re, subprocess, sys, urllib.parse, urllib.request
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")  # transformers v5 auto-loads liger-kernels -> triton (unavailable on Windows)
import torch
from datasets import Dataset, load_dataset
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer, DataCollatorForLanguageModeling,
                          Trainer, TrainingArguments)

MODEL = "Qwen/Qwen3-1.7B"
TEXT_COLUMNS = ("text", "content", "body", "abstract", "article", "document", "passage")
ASK_SYSTEM = (
    "You are a careful medical assistant. Answer briefly in plain English. "
    "Use the numbered PubMed abstracts only if relevant and cite them like [1]; ignore irrelevant ones without "
    "mentioning them. If none cover the question, answer from general medical knowledge and say so."
)
GENERAL_ASK_SYSTEM = (
    "You are a helpful domain assistant. Answer clearly and concisely in plain English. "
    "Use the numbered reference documents only if relevant and cite them like [1]; ignore irrelevant ones without "
    "mentioning them. If none cover the question, answer from general knowledge and say so."
)


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--disease", default="type 2 diabetes")
    p.add_argument("--test_term", default="diabetes", help="MedQuAD questions containing this word form the test set")
    p.add_argument("--audience", default="patients", choices=["patients", "clinicians"],
                   help="patients: also train on plain-English MedlinePlus pages, not only abstracts")
    p.add_argument("--extra_data", help="uploaded documents, <|endoftext|>-separated (from web/uploads.py)")
    p.add_argument("--extra_mode", default="add", choices=["add", "only"],
                   help="add: uploaded text joins selected sources; only: train on the uploaded text alone")
    p.add_argument("--no_pubmed", action="store_true", help="skip fetching PubMed abstracts")
    p.add_argument("--no_medlineplus", action="store_true", help="skip fetching MedlinePlus pages")
    p.add_argument("--hf_dataset", default="", help="optional Hugging Face dataset repo id to include")
    p.add_argument("--hf_split", default="train", help="Hugging Face dataset split")
    p.add_argument("--hf_column", default="", help="text column in Hugging Face dataset (auto-detected if empty)")
    p.add_argument("--hf_max_docs", type=int, default=5000, help="maximum documents to take from Hugging Face dataset")
    p.add_argument("--keywords", default="", help="comma-separated routing keywords for topic.json")
    p.add_argument("--domain_type", default="auto", choices=["auto", "medical", "general"],
                   help="domain category stored in topic.json (controls RAG isolation and assistant prompt)")
    p.add_argument("--sft", action="store_true", help="Stage 2: follow CPT with Q&A instruction tuning (SFT)")
    p.add_argument("--sft_epochs", type=float, default=1.0, help="Stage 2 SFT epochs")
    p.add_argument("--sft_lr", type=float, default=1e-4, help="Stage 2 SFT learning rate")
    p.add_argument("--sft_max", type=int, default=1000, help="maximum Stage 2 Q&A pairs")
    p.add_argument("--sft_data", default="", help="optional JSONL of {question, answer, context?} for Stage 2 SFT")
    p.add_argument("--n", type=int, default=20000)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--epochs", type=float, default=1)
    p.add_argument("--ctx", type=int, default=512)
    p.add_argument("--general", default="data/general/the-verdict.txt")
    p.add_argument("--out", default="out")
    return p.parse_args(argv)


def medlineplus(term, retmax=20):  # top 20: further down, results drift off topic
    """Plain-English MedlinePlus health-topic summaries (public domain) matching the term."""
    url = "https://wsearch.nlm.nih.gov/ws/query?" + urllib.parse.urlencode({"db": "healthTopics", "term": term, "retmax": retmax})
    x = urllib.request.urlopen(url, timeout=60).read().decode()
    pages = []
    for doc in re.findall(r"<document .*?</document>", x, re.S):
        get = lambda k: re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html.unescape(html.unescape(
            (re.search(rf'<content name="{k}">(.*?)</content>', doc, re.S) or [None, ""])[1])))).strip()
        if get("FullSummary"):
            pages.append(f"{get('title')}\n{get('FullSummary')}")
    return pages


def ngrams(text, n=12):
    w = text.lower().split()
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def load_hf_docs(repo_id, split="train", column="", max_docs=5000):
    """Load up to max_docs text documents from a Hugging Face dataset."""
    ds = load_dataset(repo_id, split=split)
    cols = {c.lower(): c for c in ds.column_names}
    col = cols.get(column.strip().lower()) if column.strip() else None
    if not col:
        col = next((cols[c] for c in TEXT_COLUMNS if c in cols), None)
    docs = []
    for row in ds:
        if col:
            text = str(row.get(col) or "").strip()
        elif "question" in cols and "answer" in cols:
            text = f"{row[cols['question']]}\n{row[cols['answer']]}".strip()
        elif "instruction" in cols and "output" in cols:
            inp = str(row.get(cols["input"]) or "").strip() if "input" in cols else ""
            q = f"{row[cols['instruction']]}\n{inp}".strip() if inp else str(row[cols["instruction"]]).strip()
            text = f"{q}\n{row[cols['output']]}".strip()
        else:
            raise ValueError(f"{repo_id}: need column {column or TEXT_COLUMNS}, question+answer, or instruction+output; found {ds.column_names}")
        if len(text) >= 20:
            docs.append(text)
            if len(docs) >= max_docs:
                break
    return docs


def load_hf_qa(repo_id, split="train", max_examples=1000):
    """Extract structured {question, answer, context} rows if an HF dataset has Q&A or instruction columns."""
    try:
        ds = load_dataset(repo_id, split=split)
    except Exception:
        return []
    cols = {c.lower(): c for c in ds.column_names}
    pairs = []
    for row in ds:
        q = a = ctx = ""
        if "question" in cols and ("answer" in cols or "long_answer" in cols):
            q = str(row.get(cols["question"]) or "").strip()
            a = str(row.get(cols.get("long_answer") or cols["answer"]) or "").strip()
            ctx = str(row.get(cols["context"]) or "").strip() if "context" in cols else ""
        elif "instruction" in cols and "output" in cols:
            q = str(row.get(cols["instruction"]) or "").strip()
            ctx = str(row.get(cols["input"]) or "").strip() if "input" in cols else ""
            a = str(row.get(cols["output"]) or "").strip()
        else:
            break
        if q and len(a) >= 15:
            pairs.append({"question": q, "answer": a[:1800], "context": ctx[:1500]})
            if len(pairs) >= max_examples:
                break
    return pairs


def load_medquad(test_term):
    """Return matching MedQuAD rows for test_term, or [] if dataset is unavailable."""
    term = test_term.strip().lower()
    if not term:
        return []
    try:
        qa = load_dataset("keivalya/MedQuad-MedicalQnADataset", split="train")
        return [r for r in qa if term in (r["Question"] or "").lower() and r["Answer"]]
    except Exception as e:
        print(f"MedQuAD unavailable ({type(e).__name__}); using held-out validation split", flush=True)
        return []


def split_heldout(docs, seed=0):
    """Hold out 10% of documents (or 10% of words if only 1 document) for validation perplexity."""
    items = list(docs)
    random.Random(seed).shuffle(items)
    if len(items) >= 2:
        n_val = max(1, round(len(items) * 0.1))
        return items[n_val:], items[:n_val]
    words = items[0].split()
    cut = max(1, int(len(words) * 0.9))
    return [" ".join(words[:cut])], [" ".join(words[cut:]) or items[0]]


def build_sft_pairs(disease, test_term, test_grams, extra_qa_path="", medquad_extra=(),
                    hf_qa_pairs=(), domain_type="medical", max_examples=1000):
    """Gather leak-filtered structured (question, answer, context) tuples for Stage 2 SFT."""
    pairs = []
    seen_q = set()

    def _add(q, a, ctx=""):
        q, a, ctx = str(q or "").strip(), str(a or "").strip(), str(ctx or "").strip()
        if not q or len(a) < 15 or q.lower() in seen_q:
            return
        if test_grams and (ngrams(a) & test_grams):
            return
        seen_q.add(q.lower())
        pairs.append({"question": q, "answer": a[:1800], "context": ctx[:1500]})

    if extra_qa_path and Path(extra_qa_path).is_file():
        for line in Path(extra_qa_path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                _add(row.get("question"), row.get("answer"), row.get("context", ""))

    for row in hf_qa_pairs:
        _add(row.get("question"), row.get("answer"), row.get("context", ""))

    for r in medquad_extra:
        _add(r.get("Question"), r.get("Answer"))

    # Only mix biomedical PubMedQA replay when adapting a medical domain
    if domain_type == "medical":
        try:
            pqa = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train")
            terms = {w for w in (disease.lower(), test_term.lower()) if w}
            topic_rows, other_rows = [], []
            for r in pqa:
                ctx = " ".join((r.get("context") or {}).get("contexts") or [])
                q, ans = r.get("question") or "", r.get("long_answer") or ""
                if any(t in q.lower() or t in ctx.lower() for t in terms):
                    topic_rows.append((q, ans, ctx))
                else:
                    other_rows.append((q, ans, ctx))
            for q, ans, ctx in topic_rows:
                _add(q, f"{ans} [1]" if ctx else ans, ctx)
            for q, ans, ctx in other_rows[:300]:  # general RAG grounding + citation style replay
                if len(pairs) >= max_examples:
                    break
                _add(q, f"{ans} [1]" if ctx else ans, ctx)
        except Exception as e:
            print(f"PubMedQA SFT source skipped ({type(e).__name__})", flush=True)

    return pairs[:max_examples]


def encode_sft_examples(pairs, tok, max_len=768, system_prompt=ASK_SYSTEM, doc_label="Abstracts"):
    """Format SFT pairs in Qwen chat template, masking prompt tokens with -100 so loss trains answers only."""
    encoded = []
    for p in pairs:
        if p["context"]:
            msgs = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"{doc_label}:\n[1] {p['context']}\n\nQuestion: {p['question']}"},
            ]
        else:
            msgs = [{"role": "user", "content": p["question"]}]
        prompt_text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        full_text = tok.apply_chat_template(msgs + [{"role": "assistant", "content": p["answer"]}],
                                            tokenize=False, add_generation_prompt=False, enable_thinking=False)
        prompt_ids = tok(prompt_text, add_special_tokens=False).input_ids
        full_ids = tok(full_text, add_special_tokens=False).input_ids[:max_len]
        if len(full_ids) <= len(prompt_ids) + 2:
            continue
        labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
        encoded.append({"input_ids": full_ids, "labels": labels})
    return encoded


def sft_collator(pad_id):
    def collate(features):
        max_len = max(len(f["input_ids"]) for f in features)
        input_ids, attention_mask, labels = [], [], []
        for f in features:
            pad = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [pad_id] * pad)
            attention_mask.append([1] * len(f["input_ids"]) + [0] * pad)
            labels.append(f["labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }
    return collate


def chunk_ppl(model, tok, text, device, max_len=1024):
    """Token-weighted perplexity over contiguous chunks of text."""
    model.eval()
    ids = tok(text, return_tensors="pt").input_ids[0]
    nll = n = 0
    with torch.no_grad():
        for i in range(0, len(ids) - 1, max_len):
            chunk = ids[i:i + max_len].unsqueeze(0).to(device)
            if chunk.shape[1] < 2:
                break
            nll += model(input_ids=chunk, labels=chunk).loss.item() * (chunk.shape[1] - 1)
            n += chunk.shape[1] - 1
    return math.exp(nll / max(n, 1))


def answer_ppl(model, tok, test, device):
    """Token-weighted perplexity of reference MedQuAD answers given their questions."""
    model.eval()
    nll = n = 0
    with torch.no_grad():
        for r in test:
            pre = tok(chat_prefix(tok, r["Question"]), return_tensors="pt").input_ids
            ans = tok(r["Answer"][:2000], return_tensors="pt").input_ids
            ids = torch.cat([pre, ans], 1)[:, :1024].to(device)
            labels = ids.clone()
            labels[:, :pre.shape[1]] = -100  # score only the answer tokens
            loss = model(input_ids=ids, labels=labels).loss
            k = int((labels != -100).sum()) - 1
            if k > 0:
                nll += loss.item() * k
                n += k
    return math.exp(nll / max(n, 1))


def chat_prefix(tok, q):
    return tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


def samples(model, tok, test, disease, device):
    model.eval()
    prompts = [r["Question"] for r in test[:3]] if test else [f"Explain {disease} clearly."]
    res = []
    with torch.no_grad():
        for q in prompts:
            ids = tok(chat_prefix(tok, q), return_tensors="pt").to(device)
            o = model.generate(**ids, max_new_tokens=120, do_sample=False)
            res.append({"q": q, "a": tok.decode(o[0, ids.input_ids.shape[1]:], skip_special_tokens=True)})
    return res


def main(argv=None):
    a = parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    only_upload = bool(a.extra_data) and a.extra_mode == "only"
    use_pubmed = not a.no_pubmed and not only_upload
    use_medlineplus = (a.audience == "patients") and not a.no_medlineplus and not only_upload
    use_hf = bool(a.hf_dataset.strip()) and not only_upload

    # 1. Gather training text from selected sources
    docs = []
    if use_pubmed:
        query = f'"{a.disease}"[tiab] AND hasabstract[text] AND english[lang] AND medline[sb]'
        data_dir = out / "domain_data"
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}
        subprocess.run([sys.executable, "-u", "prepare_pubmed.py", "--query", query, "--years", "2000-2024",
                        "--exclude_year", "0", "--n", str(a.n), "--out", str(data_dir)], check=True, env=env)
        docs += [d for d in (data_dir / "train.txt").read_text(encoding="utf-8").split("<|endoftext|>") if d.strip()]

    # 2. Test set (MedQuAD if medical & >= 10 matching questions, else 10% held-out validation split)
    qa = [] if a.domain_type == "general" else load_medquad(a.test_term)
    medquad_extra = []
    if len(qa) >= 10:
        random.Random(0).shuffle(qa)
        test = qa[:150]
        medquad_extra = qa[150:]
        eval_mode = "medquad"
        test_grams = set().union(*(ngrams(r["Answer"]) for r in qa))
    else:
        test = []
        eval_mode = "heldout_val"
        test_grams = set()

    domain_type = a.domain_type if a.domain_type != "auto" else (
        "medical" if (use_pubmed or use_medlineplus or eval_mode == "medquad") else "general"
    )

    hf_used = 0
    hf_qa_pairs = []
    if use_hf:
        hf_docs = load_hf_docs(a.hf_dataset.strip(), a.hf_split, a.hf_column, a.hf_max_docs)
        clean_hf = [d for d in hf_docs if not test_grams or not (ngrams(d) & test_grams)]
        hf_used = len(clean_hf)
        docs += clean_hf
        if a.sft:
            hf_qa_pairs = load_hf_qa(a.hf_dataset.strip(), a.hf_split, a.sft_max)
        print(f"HF dataset {a.hf_dataset}: {len(hf_docs)} docs, {hf_used} kept", flush=True)

    upload_used = 0
    if a.extra_data:
        up = [d for d in Path(a.extra_data).read_text(encoding="utf-8").split("<|endoftext|>") if d.strip()]
        clean_up = [d for d in up if not test_grams or not (ngrams(d) & test_grams)]
        print(f"uploaded docs: {len(up)}, {len(clean_up)} after removing test overlap ({a.extra_mode})", flush=True)
        assert clean_up, "no uploaded documents left after removing test overlap"
        docs += clean_up
        upload_used = len(clean_up)

    mlp_used = 0
    if use_medlineplus:
        pages = medlineplus(a.disease)
        clean = [pg for pg in pages if not test_grams or not (ngrams(pg) & test_grams)]
        if clean:
            docs += clean
            mlp_used = len(clean)
            print(f"MedlinePlus pages: {len(pages)} found, {len(clean)} kept (used once)", flush=True)
        else:
            print(f"MedlinePlus pages: {len(pages)} found, 0 kept", flush=True)

    docs = list(dict.fromkeys(docs))  # never repeat the same paper/page more than once
    assert docs, "no training documents found from the selected sources"
    (out / "corpus.txt").write_text("<|endoftext|>".join(docs), encoding="utf-8")  # saved for per-topic RAG
    val_docs = []
    if eval_mode == "heldout_val":
        docs, val_docs = split_heldout(docs, seed=0)

    random.Random(1).shuffle(docs)
    val_text = "\n\n".join(val_docs)
    test_count = len(test) if eval_mode == "medquad" else len(val_docs)
    print(f"train docs: {len(docs)}  test questions: {test_count} ({eval_mode})", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    use_fp16 = torch.cuda.is_available() and not use_bf16
    load_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_fp16 else torch.float32)

    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=load_dtype).to(device)
    general_text = Path(a.general).read_text(encoding="utf-8")

    def score_domain(m):
        return answer_ppl(m, tok, test, device) if eval_mode == "medquad" else chunk_ppl(m, tok, val_text, device)

    base = {
        "answer_ppl": score_domain(model),
        "general_ppl": chunk_ppl(model, tok, general_text, device),
        "samples": samples(model, tok, test, a.disease, device),
    }
    print("BASE", {k: v for k, v in base.items() if k != "samples"}, flush=True)

    # 3. Stage 1: LoRA continued pretraining on packed domain documents
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                             "gate_proj", "up_proj", "down_proj"]))
    if torch.cuda.is_available():
        model.enable_input_require_grads()  # required with gradient_checkpointing on frozen base + LoRA
    model.print_trainable_parameters()
    ids = tok(f"{tok.eos_token}".join(docs)).input_ids
    blocks = [ids[i:i + a.ctx] for i in range(0, len(ids) - a.ctx, a.ctx)]
    if not blocks:
        blocks = [ids[i:i + a.ctx] for i in range(0, len(ids), a.ctx) if len(ids[i:i + a.ctx]) >= 16]
    assert blocks, "not enough tokens to form a training block"
    train_ds = Dataset.from_dict({"input_ids": blocks})
    args = TrainingArguments(
        output_dir=str(out / "ckpt"),
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        learning_rate=a.lr,
        num_train_epochs=a.epochs,
        bf16=use_bf16,
        fp16=use_fp16,
        gradient_checkpointing=torch.cuda.is_available(),
        gradient_checkpointing_kwargs={"use_reentrant": False} if torch.cuda.is_available() else None,
        logging_steps=50,
        save_strategy="no",
        report_to=[],
        lr_scheduler_type="cosine",
        warmup_steps=max(1, int(0.03 * len(blocks) * a.epochs // 16)),
    )
    Trainer(model=model, args=args, train_dataset=train_ds,
            data_collator=DataCollatorForLanguageModeling(tok, mlm=False)).train()

    # 3b. Optional Stage 2: Q&A instruction tuning (SFT) on structured pairs
    sft_used = 0
    if a.sft:
        sft_pairs = build_sft_pairs(a.disease, a.test_term, test_grams, a.sft_data, medquad_extra,
                                    hf_qa_pairs, domain_type, a.sft_max)
        sys_prompt = ASK_SYSTEM if domain_type == "medical" else GENERAL_ASK_SYSTEM
        doc_label = "Abstracts" if domain_type == "medical" else "Documents"
        sft_rows = encode_sft_examples(sft_pairs, tok, max_len=max(a.ctx, 768),
                                       system_prompt=sys_prompt, doc_label=doc_label)
        if sft_rows:
            sft_used = len(sft_rows)
            print(f"Stage 2 SFT: training on {sft_used} Q&A pairs", flush=True)
            sft_args = TrainingArguments(
                output_dir=str(out / "ckpt_sft"),
                per_device_train_batch_size=2,
                gradient_accumulation_steps=8,
                learning_rate=a.sft_lr,
                num_train_epochs=a.sft_epochs,
                bf16=use_bf16,
                fp16=use_fp16,
                gradient_checkpointing=torch.cuda.is_available(),
                gradient_checkpointing_kwargs={"use_reentrant": False} if torch.cuda.is_available() else None,
                logging_steps=25,
                save_strategy="no",
                report_to=[],
                lr_scheduler_type="cosine",
                warmup_steps=max(1, int(0.05 * len(sft_rows) * a.sft_epochs // 16)),
            )
            Trainer(model=model, args=sft_args, train_dataset=sft_rows,
                    data_collator=sft_collator(tok.pad_token_id)).train()
        else:
            print("Stage 2 SFT: no structured Q&A pairs available; skipping", flush=True)

    adapted = {
        "answer_ppl": score_domain(model),
        "general_ppl": chunk_ppl(model, tok, general_text, device),
        "samples": samples(model, tok, test, a.disease, device),
    }
    print("ADAPTED", {k: v for k, v in adapted.items() if k != "samples"}, flush=True)
    model.save_pretrained(out / "adapter")
    kws = [k.strip().lower() for k in a.keywords.split(",") if k.strip()] if a.keywords.strip() else []
    if not kws:
        kws = sorted({k for k in (a.test_term.strip().lower(), a.disease.lower().removeprefix("type 2 ").removeprefix("type 1 ")) if k})
    topic_meta = {"base_model": MODEL, "domain_type": domain_type, "disease": a.disease, "keywords": kws,
                  "description": f"{a.disease}: {', '.join(kws)}"}
    (out / "adapter" / "topic.json").write_text(json.dumps(topic_meta), encoding="utf-8")

    # 4. Keep only if better: domain perplexity improves and general English rises < 10%
    keep = adapted["answer_ppl"] < base["answer_ppl"] and adapted["general_ppl"] < base["general_ppl"] * 1.10
    metrics = {
        "disease": a.disease,
        "domain_type": domain_type,
        "model": MODEL,
        "eval_mode": eval_mode,
        "train_docs": len(docs),
        "train_tokens": len(ids),
        "sft_examples": sft_used,
        "test_questions": test_count,
        "audience": a.audience,
        "pubmed_used": use_pubmed,
        "medlineplus_pages": mlp_used,
        "hf_dataset": a.hf_dataset.strip() or None,
        "hf_docs": hf_used,
        "uploaded_docs": upload_used,
        "upload_mode": a.extra_mode if a.extra_data else None,
        "lr": a.lr,
        "epochs": a.epochs,
        "ctx": a.ctx,
        "base": base,
        "adapted": adapted,
        "keep": keep,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("KEEP" if keep else "DISCARD", json.dumps({k: v for k, v in metrics.items() if k not in ("base", "adapted")}), flush=True)


if __name__ == "__main__":
    main()
