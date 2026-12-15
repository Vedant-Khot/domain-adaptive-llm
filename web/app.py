"""Web interface. Pages: Results, Ask, Train (+ New domain scope check), Docs.

Run:  python web/app.py   then open http://127.0.0.1:5000
"""
import hmac, json, os, re
from pathlib import Path
import markdown
from flask import Flask, Response, abort, redirect, render_template_string, request
import ask
import train as train_mod
import scope as scope_mod
import llm
import uploads
import ui

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = uploads.MAX_BYTES + 1024 * 1024  # Flask refuses bigger requests with 413
DISEASE_RE = re.compile(r"[A-Za-z0-9 \-',()&./+:]{2,80}")


def _render(template, title, nav, **ctx):
    body = render_template_string(template, **ctx)
    return render_template_string(ui.LAYOUT, title=title, nav=nav, body=body)


def _parse_upload_from_request():
    """Validate optional uploaded training text from request.files['upload']. Returns (docs, mode, qa_pairs)."""
    up_mode = request.form.get("upload_mode", "add")
    f = request.files.get("upload")
    if not (f and f.filename):
        return None, up_mode, []
    raw = f.read()
    up_docs = uploads.parse(f.filename, raw)
    found = uploads.pii_found(up_docs)
    if found:
        raise ValueError("it looks like it contains personal data (" + ", ".join(found) + "). Remove it and upload again")
    if request.form.get("upload_ok") != "1":
        raise ValueError("tick the box to confirm it has no personal or patient data")
    if up_mode not in ("add", "only"):
        raise ValueError("choose how to use the file")
    return up_docs, up_mode, uploads.parse_qa(f.filename, raw)


def _sample_questions(live_topics):
    presets = {
        "diabetes": "What are the treatments for type 2 diabetes?",
        "hypertension": "How is high blood pressure managed?",
        "heart_failure": "What causes heart failure symptoms?",
        "asthma": "What are the main treatments for asthma?",
        "depression": "What treatments help with depression?",
        "stroke": "What are the warning signs of a stroke?",
    }
    qs = [presets[t] for t in live_topics if t in presets]
    defaults = ["What is metformin used for?", "How does inhaled corticosteroid therapy work?", "What causes shortness of breath?"]
    for d in defaults:
        if d not in qs and len(qs) < 4:
            qs.append(d)
    return qs[:4]


def _progress_pct(job, cur):
    if job["state"] == "kept":
        return 100
    if job["state"] == "discarded":
        return 85
    detail = job.get("detail", "")
    m = re.search(r"(\d+)\s+of\s+(\d+)", detail)
    if m and int(m.group(2)) > 0:
        frac = min(1.0, int(m.group(1)) / int(m.group(2)))
        if cur == 1:
            return int(15 + 20 * frac)
        if cur == 3:
            return int(45 + 40 * frac)
    return min(95, max(8, cur * 15))


def _doc_links():
    links = []
    for p in sorted(DOCS.rglob("*.md")):
        rel = p.relative_to(DOCS).as_posix()
        label = p.stem.replace("-", " ").replace("_", " ").title() if p.parent == DOCS else rel[:-3]
        links.append((label, rel))
    return links


@app.route("/ask", methods=["GET", "POST"])
def ask_page():
    q = request.form.get("q", "").strip()[:300]
    topics, pick = list(ask.topics()), request.form.get("topic", "")
    compare = "compare" in request.form
    reason = "none"
    if not q:
        topic = None
    elif pick in topics:
        topic, reason = pick, "manual"
    elif pick == "none":
        topic, reason = None, "base"
    else:
        topic, reason = ask.route_with_reason(q)

    sources = ask.search_sources(q, topic=topic) if q else []
    a = ask.answer(q, sources, topic) if q else ""
    base_a = ask.answer(q, sources, None) if (q and compare and topic) else ""
    has_topic_rag = bool(q and topic and ask.topic_index(topic))
    if topic and ask.topic_domain(topic) != "medical":
        rag_info = f"isolated {topic.replace('_', ' ')} hybrid RAG"
    else:
        rag_info = "hybrid per-topic + general RAG" if has_topic_rag else "BM25 + dense RAG over medical corpus"
    route_label = f"{topic.replace('_', ' ')} ({reason})" if topic else ("base model (manual)" if reason == "base" else "base model (no match)")
    return _render(
        ui.ASK, title="Ask", nav="ask",
        q=q, a=a, base_a=base_a, sources=sources, topic=topic, topics=topics, pick=pick,
        compare=compare, rag_info=rag_info, route_label=route_label, sample_qs=_sample_questions(topics),
    )


@app.route("/new", methods=["GET", "POST"])
def new_domain():
    disease = request.form.get("disease", "").strip()
    audience = request.form.get("audience", "patients")
    domain_type = request.form.get("domain_type", "medical")
    if domain_type not in ("medical", "general"):
        domain_type = "medical"
    job = job_id = error = None
    up_docs, up_mode, up_qa = None, request.form.get("upload_mode", "add"), []
    if request.method == "POST":  # check the file first: fail fast, before slow searches
        try:
            up_docs, up_mode, up_qa = _parse_upload_from_request()
        except ValueError as e:
            error = f"File not used: {e}."
    if request.method == "POST" and not error:
        if not DISEASE_RE.fullmatch(disease) or audience not in ("patients", "clinicians"):
            error = "Use 2-80 letters, numbers, spaces or - ' , ( ) & . / + : for the topic."
        else:
            sc = {"disease": disease, "audience": audience, "task": "qa", "domain_type": domain_type}
            job = {"scope_review": None, "recipe_review": None, "synonyms": [disease], "review_error": ""}
            try:
                job["scope_review"], job["scope_provider"] = (
                    llm.review_scope(disease, audience) if domain_type == "medical"
                    else llm.review_scope(disease, audience, domain_type="general")
                )
                name = job["scope_review"].get("name")
                if isinstance(name, str) and DISEASE_RE.fullmatch(name.strip()) and name.strip().lower() != disease.lower():
                    job["corrected_from"], disease = disease, name.strip()  # use the fixed spelling everywhere below
                    sc["disease"] = disease
                syn = job["scope_review"].get("synonyms") or []
                job["synonyms"] = [t for t in syn if isinstance(t, str) and DISEASE_RE.fullmatch(t)
                                   and t.lower() != (job.get("corrected_from") or "").lower()][:4] or [disease]
            except Exception as e:  # reviewer down or bad output: continue with rules only
                job["review_error"] = str(e)[:120]
            try:
                sources = scope_mod.find_data(disease, audience, job["synonyms"]) if domain_type == "medical" else []
            except Exception as e:  # source API down: show it instead of a 500
                error, job = f"Could not reach a data source: {type(e).__name__}. Try again.", None
            else:
                recipe, warnings = scope_mod.decide(sc, sources)
                verdict = (job["scope_review"] or {}).get("verdict")
                tw = (job["scope_review"] or {}).get("test_word")
                job["test_word"] = tw.strip().lower() if isinstance(tw, str) and DISEASE_RE.fullmatch(tw.strip()) \
                    else re.sub(r"^type [12] ", "", disease.lower())
                only_file = up_docs is not None and up_mode == "only"  # PubMed size doesn't matter then
                job["why_not"] = ("the reviewer judged it " + verdict.replace("_", " ") if verdict in ("too_broad", "unsafe")
                                  else "too little data for training" if recipe["skip_training"] and not only_file else "")
                job["can_train"] = not job["why_not"]
                if up_docs is not None:
                    job["upload"] = {**uploads.summary(up_docs), "mode": up_mode}
                job["suggestions"] = scope_mod.search_datasets(disease, job["test_word"])
                job["google_url"] = scope_mod.google_dataset_search_url(disease)
                if job["scope_review"]:
                    try:
                        job["recipe_review"], job["recipe_provider"] = llm.review_recipe(sc, sources, recipe, warnings)
                    except Exception:
                        pass
                path = scope_mod.save_job(sc, sources, recipe, warnings, reviews={k: job.get(k) for k in
                    ("scope_review", "scope_provider", "recipe_review", "recipe_provider", "review_error",
                     "corrected_from", "test_word", "can_train", "why_not", "upload")})
                job.update(sources=sources, recipe=recipe, warnings=warnings)
                job_id = path.stem
                if up_docs is not None:
                    uploads.save(train_mod.VOLUME / "uploads" / f"{job_id}.txt", up_docs)
                    if up_qa:
                        uploads.save_sft(train_mod.VOLUME / "uploads" / f"{job_id}_sft.jsonl", up_qa)
    return _render(
        ui.NEW_FORM, title="New domain", nav="new",
        disease=disease, audience=audience, domain_type=domain_type, job=job, job_id=job_id, error=error,
        has_gpu=train_mod.has_local_gpu(), gpu_name=train_mod.local_gpu_name(),
    )


@app.route("/train", methods=["GET", "POST"])
def train_page():
    error = None
    if request.method == "POST":
        topic = request.form.get("topic", "")
        sources_form = "sources_form" in request.form
        use_pubmed = ("use_pubmed" in request.form) if sources_form else True
        use_medlineplus = ("use_medlineplus" in request.form) if sources_form else True
        audience = request.form.get("audience", "patients")
        runner = request.form.get("runner", "kaggle")
        hf_dataset = request.form.get("hf_dataset", "").strip()
        hf_column = request.form.get("hf_column", "").strip()
        keywords = request.form.get("keywords", "").strip()
        n = int(request.form.get("n", 20000) or 20000)
        epochs = float(request.form.get("epochs", 1) or 1)
        ctx = int(request.form.get("ctx", 512) or 512)
        sft = ("sft" in request.form) if sources_form else False

        if topic != "__custom__" and topic not in train_mod.TOPICS:
            abort(400)

        try:
            up_docs, up_mode, up_qa = _parse_upload_from_request()
            if topic == "__custom__":
                custom_topic = request.form.get("custom_topic", "").strip()
                if not DISEASE_RE.fullmatch(custom_topic):
                    raise ValueError("Enter a custom topic (2-80 letters, numbers, spaces or - ' , ( )).")
                slug = re.sub(r"[^a-z0-9]+", "_", custom_topic.lower()).strip("_")[:40]
                if not slug:
                    raise ValueError("Custom topic must contain letters or numbers.")
                if slug in train_mod.TOPICS:
                    slug = f"{slug[:33]}_custom"
                first_kw = next((k.strip().lower() for k in keywords.split(",") if k.strip()), "")
                test_word = first_kw or re.sub(r"^type [12] ", "", custom_topic.lower())
                term = custom_topic
            else:
                slug, term, test_word = topic, None, None

            up_path = sft_path = None
            if up_docs is not None:
                up_path = train_mod.VOLUME / "uploads" / f"{slug}.txt"
                uploads.save(up_path, up_docs)
                if up_qa:
                    sft_path = train_mod.VOLUME / "uploads" / f"{slug}_sft.jsonl"
                    uploads.save_sft(sft_path, up_qa)

            domain_type = "medical" if (use_pubmed or use_medlineplus) else "general"
            train_mod.start(
                slug, term=term, test=test_word, audience=audience,
                upload=up_path, upload_mode=up_mode, runner=runner,
                use_pubmed=use_pubmed, use_medlineplus=use_medlineplus,
                hf_dataset=hf_dataset, hf_column=hf_column,
                n=n, epochs=epochs, ctx=ctx, keywords=keywords,
                sft=(sft and runner == "local"), sft_data=sft_path,
                domain_type=domain_type,
            )
            return redirect(f"/train/{slug}", 303)
        except Exception as e:  # validation error, busy, or runner refused
            error = f"Could not start: {e}"[:300]
    jobs = train_mod.all_jobs()
    custom = [(k, j) for k, j in jobs.items() if k not in train_mod.TOPICS and j]
    return _render(
        ui.TRAIN, title="Train", nav="train",
        catalog=train_mod.CATALOG, jobs=jobs, busy=train_mod.busy(), custom=custom,
        live=set(ask.topics()), error=error,
        has_gpu=train_mod.has_local_gpu(), gpu_name=train_mod.local_gpu_name(),
    )


@app.route("/train/<slug>")
def train_job(slug):
    if not train_mod.SLUG_RE.fullmatch(slug) or not (slug in train_mod.TOPICS or train_mod.load(slug)):
        abort(404)
    try:
        job = train_mod.refresh(slug)
    except Exception as e:  # Kaggle unreachable: show the saved state, try again on the next refresh
        job = train_mod.load(slug)
        if job:
            job["detail"] = f"can't reach Kaggle ({type(e).__name__}), retrying"
    if not job:
        abort(404)
    cur = {"kept": 7, "discarded": 5}.get(job["state"], job.get("step", 0))
    page = _render(
        ui.TRAIN_JOB, title="Training", nav="train",
        job=job, name=slug.replace("_", " "), steps=train_mod.steps_for(job), cur=cur, pct=_progress_pct(job, cur),
    )
    return page.replace("<head>", '<head><meta http-equiv="refresh" content="20">', 1) if job["state"] == "running" else page


@app.route("/new/start", methods=["POST"])
def start_custom():
    job_id = request.form.get("job", "")
    path = scope_mod.JOBS / f"{job_id}.json"
    if not re.fullmatch(r"[a-z0-9-]{1,60}", job_id) or not path.is_file():
        abort(404)
    data = json.loads(path.read_text(encoding="utf-8"))
    rv = data["reviews"]
    if not rv.get("can_train"):  # re-check server side: the button is only hidden
        abort(400)
    slug = job_id.replace("-", "_")[:40]
    domain_type = data["scope"].get("domain_type", "medical")
    sources_form = "sources_form" in request.form
    use_pubmed = ("use_pubmed" in request.form) if (sources_form and domain_type == "medical") else (domain_type == "medical")
    use_medlineplus = ("use_medlineplus" in request.form) if (sources_form and domain_type == "medical") else (domain_type == "medical")
    hf_dataset = request.form.get("hf_dataset", "").strip()
    runner = request.form.get("runner", "kaggle")
    n = int(request.form.get("n", 20000) or 20000)
    epochs = float(request.form.get("epochs", 1) or 1)
    sft = ("sft" in request.form) if sources_form else False
    try:
        up = rv.get("upload")
        up_path = train_mod.VOLUME / "uploads" / f"{job_id}.txt"
        sft_path = train_mod.VOLUME / "uploads" / f"{job_id}_sft.jsonl"
        if up and not up_path.is_file():
            raise RuntimeError("the uploaded file is gone; check the topic again with the file")
        train_mod.start(slug, term=data["scope"]["disease"], test=rv["test_word"], audience=data["scope"]["audience"],
                        upload=up_path if up else None, upload_mode=(up or {}).get("mode", "add"),
                        runner=runner, use_pubmed=use_pubmed, use_medlineplus=use_medlineplus, hf_dataset=hf_dataset,
                        n=n, epochs=epochs, sft=(sft and runner == "local"), sft_data=sft_path if sft_path.is_file() else None,
                        domain_type=domain_type)
    except Exception as e:  # busy, or runner refused
        body = render_template_string('<div class="card"><h1>Could not start</h1><div class="alert alert-fail">{{ e }}</div><p><a href="/train">← Train page</a></p></div>', e=str(e)[:300])
        return render_template_string(ui.LAYOUT, title="Train", nav="train", body=body)
    data["status"] = "training"
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return redirect(f"/train/{slug}", 303)


@app.before_request
def require_password():
    # HTTP Basic auth when APP_PASSWORD is set (deployed); open locally when it isn't
    pw = os.environ.get("APP_PASSWORD")
    auth = request.authorization
    if pw and not (auth and auth.password and hmac.compare_digest(auth.password, pw)):
        return Response("Login required", 401, {"WWW-Authenticate": 'Basic realm="domain-adaptive-llm"'})


def load_results():
    data = json.loads((ROOT / "results.json").read_text(encoding="utf-8"))
    base, t = data["base"], data["targets"]
    for r in data["runs"]:
        if r["status"] == "done":
            r["unseen_change"] = r["unseen_ppl"] / base["unseen_ppl"] - 1
            r["general_change"] = r["general_ppl"] / base["general_ppl"] - 1
            r["unseen_ok"] = r["unseen_change"] <= t["unseen_change_max"]
            r["general_ok"] = r["general_change"] <= t["general_change_max"]
    return data


@app.route("/")
def results():
    d = load_results()
    jobs = [j for j in train_mod.all_jobs().values() if j and j.get("runner") == "local"]
    live_topics = list(ask.topics())
    done_local = [j for j in jobs if j.get("state") in ("kept", "discarded")]
    kept_local = sum(1 for j in done_local if j.get("state") == "kept")
    return _render(
        ui.RESULTS, title="Results", nav="results",
        base=d["base"], t=d["targets"], runs=d["runs"], ad=d.get("adapters"),
        local_jobs=jobs, live_count=len(live_topics), running_topic=train_mod.busy(),
        done_local=len(done_local), kept_local=kept_local,
    )


@app.route("/docs/<path:name>")
def docs(name):
    path = (DOCS / name).resolve()
    if not path.is_relative_to(DOCS) or path.suffix != ".md" or not path.is_file():  # block ../ escapes
        abort(404)
    html = markdown.markdown(path.read_text(encoding="utf-8"), extensions=["tables", "fenced_code"])
    rel = path.relative_to(DOCS).as_posix()
    return _render(ui.DOCS_PAGE, title=path.stem, nav="docs", html=html, doc_links=_doc_links(), current_doc=rel)


def _tokenize_preview(text):
    try:
        from llm_core.data import get_bpe_tokenizer
        tok = get_bpe_tokenizer()
        ids = tok.encode(text)
        return [(tok.decode([i]), i) for i in ids[:40]]
    except Exception:
        return [(w, idx) for idx, w in enumerate(text.split()[:40])]


def _routing_inventory():
    rows = []
    if not ask.ADAPTERS.is_dir():
        return rows
    for f in sorted(ask.ADAPTERS.glob("*/topic.json")):
        meta = json.loads(f.read_text(encoding="utf-8"))
        base = meta.get("base_model")
        cfg = f.parent / "adapter_config.json"
        if not base and cfg.is_file():
            base = json.loads(cfg.read_text(encoding="utf-8")).get("base_model_name_or_path")
        base_label = (base or ask.MODEL_ID).split("/")[-1]
        rows.append({
            "name": f.parent.name,
            "base": base_label,
            "keywords": meta.get("keywords", []),
            "active": (not base or base == ask.MODEL_ID),
        })
    return rows


@app.route("/learn", methods=["GET", "POST"])
def learn_page():
    tok_text = request.form.get("tok_text", "pembrolizumab causes dyspnea in asthma").strip()[:200]
    sim_q = request.form.get("sim_q", "").strip()[:200]
    tokens = _tokenize_preview(tok_text) if tok_text else []
    sim_ran = request.method == "POST" and bool(sim_q)
    sim_topic, sim_reason, sim_hits = None, "none", []
    if sim_ran:
        sim_topic, sim_reason = ask.route_with_reason(sim_q)
        sim_hits = ask.search_sources(sim_q, topic=sim_topic, k=3)
    return _render(
        ui.LEARN, title="Learn", nav="learn",
        tok_text=tok_text, tokens=tokens, sim_q=sim_q, sim_ran=sim_ran,
        sim_topic=sim_topic, sim_reason=sim_reason, sim_hits=sim_hits,
        routing_rows=_routing_inventory(),
    )


@app.route("/learn/tracer")
def learn_tracer():
    tracer = ROOT / "llm_tracer.html"
    if not tracer.is_file():
        abort(404)
    return Response(tracer.read_text(encoding="utf-8"), mimetype="text/html")


@app.route("/learn/training")
def learn_training():
    return _render(ui.TRAINING_GUIDE, title="Training Guide", nav="learn")


if __name__ == "__main__":
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 5000)), debug=False)
