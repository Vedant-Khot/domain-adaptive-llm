"""Phase 3: LoRA continued pretraining of Qwen3-0.6B on one disease, then base-vs-adapted test.

Test set: MedQuAD Q&A about the disease (NIH answers), never in training (training = PubMed abstracts only).
Metrics (lower is better):
  answer_ppl   perplexity of the reference answer given the question (chat format)
  general_ppl  perplexity on general English (forgetting check)
Outputs: out/adapter/ (LoRA weights), out/metrics.json
"""
import argparse, json, math, random, subprocess, sys
from pathlib import Path
import torch
from datasets import Dataset, load_dataset
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer, DataCollatorForLanguageModeling,
                          Trainer, TrainingArguments)

p = argparse.ArgumentParser()
p.add_argument("--disease", default="type 2 diabetes")
p.add_argument("--test_term", default="diabetes", help="MedQuAD questions containing this word form the test set")
p.add_argument("--audience", default="patients", choices=["patients", "clinicians"],
               help="patients: also train on plain-English MedlinePlus pages, not only abstracts")
p.add_argument("--extra_data", help="uploaded documents, <|endoftext|>-separated (from web/uploads.py)")
p.add_argument("--extra_mode", default="add", choices=["add", "only"],
               help="add: uploaded text joins PubMed (+ MedlinePlus); only: train on the uploaded text alone")
p.add_argument("--n", type=int, default=20000)
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--epochs", type=float, default=1)
p.add_argument("--ctx", type=int, default=512)
p.add_argument("--general", default="data/general/the-verdict.txt")
p.add_argument("--out", default="out")
a = p.parse_args()
MODEL = "Qwen/Qwen3-0.6B"
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

# 1. Training text: PubMed abstracts for the disease, spread across years
query = f'"{a.disease}"[tiab] AND hasabstract[text] AND english[lang] AND medline[sb]'
only_upload = bool(a.extra_data) and a.extra_mode == "only"
if only_upload:
    docs = []
else:
    subprocess.run([sys.executable, "prepare_pubmed.py", "--query", query, "--years", "2000-2024", "--exclude_year", "0",
                    "--n", str(a.n), "--out", "data/domain"], check=True)
    docs = Path("data/domain/train.txt").read_text(encoding="utf-8").split("<|endoftext|>")

# 2. Test set (fixed seed, built before training)
qa = load_dataset("keivalya/MedQuad-MedicalQnADataset", split="train")
qa = [r for r in qa if a.test_term in (r["Question"] or "").lower() and r["Answer"]]
random.Random(0).shuffle(qa)
test = qa[:150]
assert len(test) >= 10, f"only {len(test)} MedQuAD questions contain '{a.test_term}': too few to judge the adapter"


def medlineplus(term, retmax=20):  # top 20: further down, results drift off topic
    """Plain-English MedlinePlus health-topic summaries (public domain) matching the term."""
    import html, re, urllib.parse, urllib.request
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


test_grams = set().union(*(ngrams(r["Answer"]) for r in qa))  # all MedQuAD answers on the topic, not only the 150
upload_used = 0
if a.extra_data:
    up = [d for d in Path(a.extra_data).read_text(encoding="utf-8").split("<|endoftext|>") if d.strip()]
    clean_up = [d for d in up if not ngrams(d) & test_grams]  # an upload must not contain the test answers
    print(f"uploaded docs: {len(up)}, {len(clean_up)} after removing test overlap ({a.extra_mode})")
    assert clean_up, "no uploaded documents left after removing test overlap"
    docs += clean_up
    upload_used = len(clean_up)

mlp_used = 0
if a.audience == "patients" and not only_upload:
    pages = medlineplus(a.disease)
    clean = [pg for pg in pages if not ngrams(pg) & test_grams]  # a shared 12-word run = possible test leak
    if clean:
        # shortcut: repeat the few pages so they are ~10% of training words (else 18k abstracts drown them); swap for
        # a larger plain-English source if answers start parroting MedlinePlus
        rep = max(1, min(20, round(0.1 * sum(len(d.split()) for d in docs) / sum(len(pg.split()) for pg in clean))))
        docs += clean * rep
        mlp_used = len(clean)
    print(f"MedlinePlus pages: {len(pages)} found, {len(clean)} after removing test overlap"
          + (f", repeated x{rep}" if clean else ""))
random.Random(1).shuffle(docs)
print(f"train docs: {len(docs)}  test questions: {len(test)}")

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32).cuda()


def chat_prefix(q):
    return tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


@torch.no_grad()
def answer_ppl(m):
    m.eval(); nll = n = 0
    for r in test:
        pre = tok(chat_prefix(r["Question"]), return_tensors="pt").input_ids
        ans = tok(r["Answer"][:2000], return_tensors="pt").input_ids
        ids = torch.cat([pre, ans], 1)[:, :1024].cuda()
        labels = ids.clone(); labels[:, :pre.shape[1]] = -100  # score only the answer tokens
        loss = m(input_ids=ids, labels=labels).loss
        k = int((labels != -100).sum()) - 1
        nll += loss.item() * k; n += k
    return math.exp(nll / n)


@torch.no_grad()
def general_ppl(m):
    m.eval()
    ids = tok(Path(a.general).read_text(encoding="utf-8"), return_tensors="pt").input_ids[0]
    nll = n = 0
    for i in range(0, len(ids) - 1, 1024):
        chunk = ids[i:i + 1024].unsqueeze(0).cuda()
        if chunk.shape[1] < 2:
            break
        nll += m(input_ids=chunk, labels=chunk).loss.item() * (chunk.shape[1] - 1); n += chunk.shape[1] - 1
    return math.exp(nll / n)


@torch.no_grad()
def samples(m):
    m.eval(); res = []
    for r in test[:3]:
        ids = tok(chat_prefix(r["Question"]), return_tensors="pt").to("cuda")
        o = m.generate(**ids, max_new_tokens=120, do_sample=False)
        res.append({"q": r["Question"], "a": tok.decode(o[0, ids.input_ids.shape[1]:], skip_special_tokens=True)})
    return res


base = {"answer_ppl": answer_ppl(model), "general_ppl": general_ppl(model), "samples": samples(model)}
print("BASE", {k: v for k, v in base.items() if k != "samples"})

# 3. LoRA training on packed abstracts
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                         "gate_proj", "up_proj", "down_proj"]))
model.print_trainable_parameters()
ids = tok(f"{tok.eos_token}".join(docs)).input_ids
blocks = [ids[i:i + a.ctx] for i in range(0, len(ids) - a.ctx, a.ctx)]
train = Dataset.from_dict({"input_ids": blocks})
args = TrainingArguments(output_dir=str(out / "ckpt"), per_device_train_batch_size=2, gradient_accumulation_steps=8,  # same 16 per step; 4 hit OOM on a T4
                         learning_rate=a.lr, num_train_epochs=a.epochs, fp16=True, logging_steps=50,
                         save_strategy="no", report_to=[], lr_scheduler_type="cosine",
                         warmup_steps=max(1, int(0.03 * len(blocks) * a.epochs // 16)))  # 3% of steps; warmup_ratio is gone in transformers v5
Trainer(model=model, args=args, train_dataset=train,
        data_collator=DataCollatorForLanguageModeling(tok, mlm=False)).train()

adapted = {"answer_ppl": answer_ppl(model), "general_ppl": general_ppl(model), "samples": samples(model)}
print("ADAPTED", {k: v for k, v in adapted.items() if k != "samples"})
model.save_pretrained(out / "adapter")
(out / "adapter" / "topic.json").write_text(json.dumps({"keywords": sorted({a.test_term, a.disease.lower().removeprefix("type 2 ").removeprefix("type 1 ")})}))  # D20 routing

# 4. Keep only if better: answers improve and general English rises < 10%
keep = adapted["answer_ppl"] < base["answer_ppl"] and adapted["general_ppl"] < base["general_ppl"] * 1.10
metrics = {"disease": a.disease, "model": MODEL, "train_docs": len(docs), "train_tokens": len(ids),
           "test_questions": len(test), "audience": a.audience, "medlineplus_pages": mlp_used, "uploaded_docs": upload_used, "upload_mode": a.extra_mode if a.extra_data else None, "lr": a.lr, "epochs": a.epochs, "base": base, "adapted": adapted, "keep": keep}
(out / "metrics.json").write_text(json.dumps(metrics, indent=2))
print("KEEP" if keep else "DISCARD", json.dumps({k: v for k, v in metrics.items() if k not in ("base", "adapted")}))
