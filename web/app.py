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

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = uploads.MAX_BYTES + 1024 * 1024  # Flask refuses bigger requests with 413

LAYOUT = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{ title }} · Domain-Adaptive LLM</title>
<style>
 body{font-family:system-ui,sans-serif;max-width:1100px;margin:0 auto;padding:1rem 1.5rem;color:#1a1a1a;line-height:1.5}
 nav a{margin-right:1rem} table{border-collapse:collapse;width:100%;margin:1rem 0}
 th,td{border:1px solid #ccc;padding:.4rem .6rem;text-align:left;vertical-align:top} th{background:#f3f3f3}
 td.num{text-align:right;font-variant-numeric:tabular-nums}
 .pass{color:#0a6b2e;font-weight:600} .fail{color:#a4161a;font-weight:600} .muted{color:#666}
 pre,code{background:#f6f6f6} pre{padding:.6rem;overflow-x:auto}
 ol.steps{list-style:none;padding:0} ol.steps li{padding:.35rem 0} .spin{display:inline-block;width:.9em;height:.9em;border:2px solid #999;
  border-top-color:transparent;border-radius:50%;animation:spin 1s linear infinite;vertical-align:-.1em}
 @keyframes spin{to{transform:rotate(360deg)}} @media (prefers-reduced-motion:reduce){.spin{animation:none}}
</style></head><body>
<nav aria-label="Main"><a href="/">Results</a><a href="/ask">Ask</a><a href="/train">Train</a><a href="/docs/README.md">Docs</a></nav>
<main>{{ body|safe }}</main></body></html>"""

RESULTS = """
<h1>Results</h1>
<p>Base GPT-2: unseen medical ppl <b>{{ base.unseen_ppl }}</b>, general ppl <b>{{ base.general_ppl }}</b>,
grammar {{ base.grammar }}, facts {{ base.facts }}.
Targets: medical change ≤ {{ '%+d%%' % (t.unseen_change_max*100) }}, general change ≤ {{ '%+d%%' % (t.general_change_max*100) }},
grammar ≥ {{ t.grammar_min }}/8.</p>
<table>
<caption class="muted">Perplexity: lower is better. Change is relative to base GPT-2.</caption>
<thead><tr><th scope="col">Version</th><th scope="col">Date</th><th scope="col">Status</th><th scope="col">Data / training</th>
<th scope="col">Unseen medical ppl</th><th scope="col">General ppl</th><th scope="col">Grammar</th><th scope="col">Facts</th></tr></thead>
<tbody>
{% for r in runs %}<tr>
 <th scope="row"><a href="/docs/experiments/{{ r.version }}.md">{{ r.version }}</a></th>
 <td>{{ r.date }}</td><td>{{ r.status }}</td>
 {% if r.status == 'done' %}
 <td>{{ r.model }}<br>{{ r.data }}<br>{{ r.training }}</td>
 <td class="num">{{ r.unseen_ppl }} <span class="{{ 'pass' if r.unseen_ok else 'fail' }}">({{ '%+.0f%%' % (r.unseen_change*100) }})</span></td>
 <td class="num">{{ r.general_ppl }} <span class="{{ 'pass' if r.general_ok else 'fail' }}">({{ '%+.0f%%' % (r.general_change*100) }})</span></td>
 <td>{{ r.grammar or '–' }}</td><td>{{ r.facts or '–' }}</td>
 {% else %}<td colspan="5" class="muted">{{ r.note }}</td>{% endif %}
</tr>{% endfor %}
</tbody></table>
<p class="muted">Green = meets target, red = misses it. Source: <code>results.json</code>.</p>
{% if ad %}
<h2>Topic adapters (Ask page)</h2>
<p>{{ ad.model }}. Keep rule: {{ ad.keep_rule }}. Test: MedQuAD answers for the topic (<a href="/docs/experiments/adapters.md">details</a>).</p>
<table>
<caption class="muted">Perplexity: lower is better. Change is relative to base Qwen3-0.6B.</caption>
<thead><tr><th scope="col">Topic</th><th scope="col">Date</th><th scope="col">Status</th><th scope="col">Test questions</th>
<th scope="col">Topic answer ppl</th><th scope="col">General ppl</th></tr></thead>
<tbody>
{% for r in ad.runs %}<tr><th scope="row">{{ r.name }}</th><td>{{ r.date }}</td><td>{{ r.status }}</td>
 {% if r.answer_ppl %}<td class="num">{{ r.test_questions }}</td>
 <td class="num">{{ r.base_answer_ppl }} → {{ r.answer_ppl }} <span class="{{ 'pass' if r.answer_ppl < r.base_answer_ppl else 'fail' }}">({{ '%+.0f%%' % ((r.answer_ppl / r.base_answer_ppl - 1) * 100) }})</span></td>
 <td class="num">{{ r.base_general_ppl }} → {{ r.general_ppl }} <span class="{{ 'pass' if r.general_ppl <= r.base_general_ppl * 1.10 else 'fail' }}">({{ '%+.0f%%' % ((r.general_ppl / r.base_general_ppl - 1) * 100) }})</span></td>
 {% else %}<td colspan="3" class="muted">{{ r.note }}</td>{% endif %}</tr>{% endfor %}
</tbody></table>
{% endif %}"""


ASK = """
<h1>Ask</h1>
<form method="post">
 <label for="q">Medical question</label><br>
 <input id="q" name="q" value="{{ q }}" maxlength="300" required style="width:70%;padding:.4rem">
 <label for="topic">Adapter</label>
 <select id="topic" name="topic"><option value="">Auto (by topic in question)</option>
 {% for t in topics %}<option value="{{ t }}" {{ 'selected' if t == pick }}>{{ t.replace('_', ' ') }}</option>{% endfor %}
 <option value="none" {{ 'selected' if pick == 'none' }}>None (base model)</option></select>
 <button type="submit" style="padding:.4rem .8rem">Ask</button>
</form>
<p class="muted">Model: Qwen3-1.7B{% if q %} + {{ topic + ' adapter' if topic else 'no adapter (no matching topic in the question)' }}{% else %}, plus a matching topic adapter (keyword + semantic routing){% endif %}. Search: {{ rag_info }}.
Small model: check the sources. Not medical advice.</p>
{% if q %}
 <h2>Answer</h2><p>{{ a or '(no answer)' }}</p>
 <h2>Sources</h2>
 {% for s in sources %}<details {{ 'open' if loop.first }}><summary>{{ s.split('\\n')[0][:120] }}</summary><p>{{ s }}</p></details>
 {% else %}<p>No matching abstracts.</p>{% endfor %}
{% endif %}"""


@app.route("/ask", methods=["GET", "POST"])
def ask_page():
    q = request.form.get("q", "").strip()[:300]
    topics, pick = list(ask.topics()), request.form.get("topic", "")
    topic = pick if pick in topics else None if pick == "none" else (ask.route(q) if q else None)
    sources = ask.search_sources(q, topic=topic) if q else []
    a = ask.answer(q, sources, topic) if q else ""
    rag_info = "hybrid per-topic + general RAG" if topic and ask.topic_index(topic) else "BM25 + dense RAG over medical corpus"
    body = render_template_string(ASK, q=q, a=a, sources=sources, topic=topic, topics=topics, pick=pick, rag_info=rag_info)
    return render_template_string(LAYOUT, title="Ask", body=body)

NEW_FORM = """
<h1>New domain</h1>
<form method="post" enctype="multipart/form-data">
 <p><label for="disease">Disease or topic</label><br>
 <input id="disease" name="disease" value="{{ disease }}" maxlength="80" required placeholder="e.g. type 2 diabetes" style="width:50%;padding:.4rem"></p>
 <fieldset><legend>Audience</legend>
  <label><input type="radio" name="audience" value="patients" {{ 'checked' if audience != 'clinicians' }}> Patients (plain English)</label>
  <label><input type="radio" name="audience" value="clinicians" {{ 'checked' if audience == 'clinicians' }}> Clinicians</label>
 </fieldset>
 <p>Task: question answering</p>
 <fieldset><legend>Your own training text (optional)</legend>
  <p><label for="upload">File: .txt (blank line between documents), .csv or .jsonl (a "text" column, or "question" + "answer"), up to 50 MB</label><br>
  <input type="file" id="upload" name="upload" accept=".txt,.csv,.jsonl"></p>
  <label><input type="radio" name="upload_mode" value="add" checked> Add to PubMed and MedlinePlus</label>
  <label><input type="radio" name="upload_mode" value="only"> Train on my file only</label>
  <p><label><input type="checkbox" name="upload_ok" value="1"> The file has <b>no personal or patient data</b>, and I'm allowed to use this text.</label></p>
 </fieldset>
 <button type="submit" style="padding:.4rem .8rem">Find data and recipe</button>
</form>
{% if error %}<p class="fail" role="alert">{{ error }}</p>{% endif %}
{% if job %}
 {% if job.upload %}<h2>Your file</h2>
  <p>{{ '{:,}'.format(job.upload.docs) }} documents, {{ '{:,}'.format(job.upload.words) }} words,
  {{ 'added to PubMed and MedlinePlus' if job.upload.mode == 'add' else 'used on its own' }}.
  Documents that share a 12-word run with a test answer are removed before training.</p>
  {% for d in job.upload.samples %}<blockquote class="muted">{{ d }}…</blockquote>{% endfor %}{% endif %}
 {% if job.corrected_from %}<p>Searched as <b>{{ disease }}</b> (spelling corrected from "{{ job.corrected_from }}").</p>{% endif %}
 <h2>Reviewer: scope</h2>
 {% if job.scope_review %}<p><b class="{{ 'pass' if job.scope_review.verdict == 'ok' else 'fail' }}">{{ job.scope_review.verdict }}</b>: {{ job.scope_review.reason }}
  {% if job.scope_review.narrower %}<br>Suggested narrower scope: <i>{{ job.scope_review.narrower }}</i>
   <form method="post" style="display:inline"><input type="hidden" name="disease" value="{{ job.scope_review.narrower }}">
   <input type="hidden" name="audience" value="{{ audience }}"><button type="submit">Use this scope</button></form>{% endif %}
  <br><span class="muted">by {{ job.scope_provider }}; search terms used: {{ job.synonyms|join(', ') }}</span></p>
 {% else %}<p class="muted">Reviewer unavailable ({{ job.review_error }}). Rules only.</p>{% endif %}
 <h2>Data found (verified by code)</h2>
 <table><thead><tr><th scope="col">Source</th><th scope="col">Query / id</th><th scope="col">Found</th><th scope="col">License</th></tr></thead><tbody>
 {% for s in job.sources %}<tr><td>{{ s.source }}</td><td><code>{{ s.query }}</code>{% if s.examples %}<br><span class="muted">{{ s.examples|join(', ') }}</span>{% endif %}</td>
  <td class="{{ 'pass' if s.ok else 'fail' }}">{{ '{:,}'.format(s.count) if s.count is not none else ('exists' if s.ok else 'not found') }}</td><td>{{ s.license or '–' }}</td></tr>{% endfor %}
 </tbody></table>
 <h2>Other datasets (suggestions)</h2>
 <p class="muted">Found by keyword search; not checked and not used for training. Open one to judge it yourself.</p>
 {% if job.suggestions %}<table><thead><tr><th scope="col">Site</th><th scope="col">Dataset</th><th scope="col">License</th><th scope="col">Popularity</th></tr></thead><tbody>
 {% for d in job.suggestions %}<tr><td>{{ d.site }}</td><td><a href="{{ d.url }}" rel="noopener noreferrer" target="_blank">{{ d.name }}</a></td><td>{{ d.license }}</td><td class="num">{{ d.popularity }}</td></tr>{% endfor %}
 </tbody></table>{% else %}<p class="muted">No matching datasets on Hugging Face or Kaggle.</p>{% endif %}
 <p><a href="{{ job.google_url }}" rel="noopener noreferrer" target="_blank">Search Google Dataset Search for "{{ disease }}"</a> (opens in a new tab)</p>
 <h2>Recipe (rules)</h2>
 <ul>{% for k, v in job.recipe.items() %}<li><b>{{ k }}</b>: {{ '{:,}'.format(v) if v is number and v is not boolean and v > 999 else v }}</li>{% endfor %}</ul>
 {% for w in job.warnings %}<p class="fail">⚠ {{ w }}</p>{% endfor %}
 {% if job.recipe_review %}<h2>Reviewer: recipe</h2>
  <p><b class="{{ 'pass' if job.recipe_review.verdict == 'approve' else 'fail' }}">{{ job.recipe_review.verdict }}</b> <span class="muted">by {{ job.recipe_provider }} (advice only; rules decide)</span></p>
  <ul>{% for r in job.recipe_review.reasons or [] %}<li>{{ r }}</li>{% endfor %}{% for r in job.recipe_review.suggestions or [] %}<li>Suggestion: {{ r }}</li>{% endfor %}</ul>
 {% endif %}
 {% if job.can_train %}
 <form method="post" action="/new/start"><input type="hidden" name="job" value="{{ job_id }}"><input type="hidden" name="sources_form" value="1">
  <fieldset><legend>Where &amp; what to train</legend>
   <label><input type="radio" name="runner" value="local" {{ 'checked' if has_gpu else 'disabled' }}> Local GPU{% if gpu_name %} ({{ gpu_name }}){% else %} (none detected){% endif %}</label>
   <label><input type="radio" name="runner" value="kaggle" {{ 'checked' if not has_gpu }}> Kaggle (cloud GPU)</label><br>
   <label><input type="checkbox" name="use_pubmed" value="1" checked> PubMed abstracts</label>
   {% if audience == 'patients' %}<label><input type="checkbox" name="use_medlineplus" value="1" checked> MedlinePlus plain-English pages</label>{% endif %}
   <label>Max abstracts <select name="n"><option value="2000">2,000 (fast)</option><option value="5000">5,000</option><option value="20000" selected>20,000 (full)</option></select></label>
   <label>Epochs <select name="epochs"><option value="1" selected>1</option><option value="2">2</option><option value="3">3</option></select></label>
   <label><input type="checkbox" name="sft" value="1" checked> Stage 2 Q&amp;A tuning (SFT)</label>
  </fieldset>
  <button type="submit" style="padding:.4rem .8rem">Start training</button></form>
 <p class="muted">Test questions: MedQuAD questions containing "{{ job.test_word }}" (or a 10% held-out split if fewer than 10 match).
 {% if audience == 'patients' %}Plain-English MedlinePlus pages can be included alongside abstracts.{% endif %}</p>
 {% else %}<p class="fail">Not trainable as is: {{ job.why_not }}</p>{% endif %}
{% endif %}"""

DISEASE_RE = re.compile(r"[A-Za-z0-9 \-',()]{2,80}")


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


@app.route("/new", methods=["GET", "POST"])
def new_domain():
    disease = request.form.get("disease", "").strip()
    audience = request.form.get("audience", "patients")
    job = job_id = error = None
    up_docs, up_mode, up_qa = None, request.form.get("upload_mode", "add"), []
    if request.method == "POST":  # check the file first: fail fast, before slow searches
        try:
            up_docs, up_mode, up_qa = _parse_upload_from_request()
        except ValueError as e:
            error = f"File not used: {e}."
    if request.method == "POST" and not error:
        if not DISEASE_RE.fullmatch(disease) or audience not in ("patients", "clinicians"):
            error = "Use 2-80 letters, numbers, spaces or - ' , ( ) for the topic."
        else:
            sc = {"disease": disease, "audience": audience, "task": "qa"}
            job = {"scope_review": None, "recipe_review": None, "synonyms": [disease], "review_error": ""}
            try:
                job["scope_review"], job["scope_provider"] = llm.review_scope(disease, audience)
                name = job["scope_review"].get("name")
                if isinstance(name, str) and DISEASE_RE.fullmatch(name.strip()) and name.strip().lower() != disease.lower():
                    job["corrected_from"], disease = disease, name.strip()  # use the fixed spelling everywhere below
                    sc["disease"] = disease
                syn = job["scope_review"].get("synonyms") or []
                # the typed (misspelt) name is dropped when corrected: it only adds noise to searches
                job["synonyms"] = [t for t in syn if isinstance(t, str) and DISEASE_RE.fullmatch(t)
                                   and t.lower() != (job.get("corrected_from") or "").lower()][:4] or [disease]
            except Exception as e:  # reviewer down or bad output: continue with rules only
                job["review_error"] = str(e)[:120]
            try:
                sources = scope_mod.find_data(disease, audience, job["synonyms"])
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
                if up_docs is not None:  # on the volume: start_custom sends it to Kaggle or local GPU with the run
                    uploads.save(train_mod.VOLUME / "uploads" / f"{job_id}.txt", up_docs)
                    if up_qa:
                        uploads.save_sft(train_mod.VOLUME / "uploads" / f"{job_id}_sft.jsonl", up_qa)
    body = render_template_string(NEW_FORM, disease=disease, audience=audience, job=job, job_id=job_id, error=error,
                                  has_gpu=train_mod.has_local_gpu(), gpu_name=train_mod.local_gpu_name())
    return render_template_string(LAYOUT, title="New domain", body=body)


TRAIN = """
<h1>Train a topic adapter</h1>
<p>Choose a topic and what data to train on (LoRA on Qwen3-1.7B). A kept adapter goes live on Ask automatically.</p>
{% if error %}<p class="fail" role="alert">{{ error }}</p>{% endif %}
<form method="post" enctype="multipart/form-data">
<input type="hidden" name="sources_form" value="1">
<table><caption class="muted">One run at a time. Catalog topics have MedQuAD test questions; custom topics fall back to a 10% validation split if needed.</caption>
<thead><tr><th scope="col">Choose</th><th scope="col">Topic</th><th scope="col">PubMed search</th><th scope="col">Test questions</th><th scope="col">Status</th></tr></thead>
<tbody>{% for slug, term, test, n in catalog %}{% set j = jobs[slug] %}<tr>
 <td><input type="radio" name="topic" id="t-{{ slug }}" value="{{ slug }}" {{ 'disabled' if busy }} required></td>
 <th scope="row"><label for="t-{{ slug }}">{{ slug.replace('_', ' ') }}</label></th><td>"{{ term }}"</td><td class="num">{{ n }}</td>
 <td>{% if j %}<a href="/train/{{ slug }}">{{ j.state }}</a>{% elif slug in live %}<span class="pass">live</span>{% else %}<span class="muted">not trained</span>{% endif %}</td>
</tr>{% endfor %}
<tr>
 <td><input type="radio" name="topic" id="t-custom" value="__custom__" {{ 'disabled' if busy }} required></td>
 <th scope="row"><label for="t-custom">Custom topic</label></th>
 <td colspan="3">
  <input type="text" name="custom_topic" placeholder="e.g. migraine, sleep apnea, cardiology" maxlength="80" style="width:48%;padding:.25rem">
  <input type="text" name="keywords" placeholder="routing keywords (optional, comma-separated)" maxlength="120" style="width:48%;padding:.25rem">
 </td>
</tr></tbody></table>

<fieldset><legend>What to train on</legend>
 <p>Audience:
  <label><input type="radio" name="audience" value="patients" checked> Patients (plain English)</label>
  <label><input type="radio" name="audience" value="clinicians"> Clinicians</label>
 </p>
 <p>
  <label><input type="checkbox" name="use_pubmed" value="1" checked> PubMed abstracts</label>
  <label style="margin-left:.6rem">Max abstracts:
   <select name="n"><option value="2000">2,000 (fast)</option><option value="5000" selected>5,000</option><option value="20000">20,000 (full)</option></select>
  </label>
  <label style="margin-left:.8rem"><input type="checkbox" name="use_medlineplus" value="1" checked> MedlinePlus pages (patients)</label>
 </p>
 <p>
  <label for="hf_dataset">Hugging Face dataset (optional):</label>
  <input id="hf_dataset" name="hf_dataset" placeholder="e.g. keivalya/MedQuad-MedicalQnADataset" style="width:36%;padding:.25rem">
  <input name="hf_column" placeholder="text column (optional)" style="width:20%;padding:.25rem">
 </p>
 <p>
  <label for="train-upload">Upload your own file (.txt, .csv, .jsonl):</label>
  <input type="file" id="train-upload" name="upload" accept=".txt,.csv,.jsonl">
  <label><input type="radio" name="upload_mode" value="add" checked> Add to selected sources</label>
  <label><input type="radio" name="upload_mode" value="only"> Train on file only</label><br>
  <label><input type="checkbox" name="upload_ok" value="1"> The file has <b>no personal or patient data</b>, and I'm allowed to use this text.</label>
 </p>
</fieldset>

<fieldset><legend>Where &amp; how to train</legend>
 <label><input type="radio" name="runner" value="local" {{ 'checked' if has_gpu else 'disabled' }}> Local GPU{% if gpu_name %} ({{ gpu_name }}){% else %} (none detected){% endif %}</label>
 <label style="margin-left:.8rem"><input type="radio" name="runner" value="kaggle" {{ 'checked' if not has_gpu }}> Kaggle (cloud GPU)</label>
 <label style="margin-left:1rem">Epochs:
  <select name="epochs"><option value="1" selected>1</option><option value="2">2</option><option value="3">3</option></select>
 </label>
 <label style="margin-left:.6rem">Context:
  <select name="ctx"><option value="512" selected>512</option><option value="256">256</option></select>
 </label>
 <label style="margin-left:.8rem"><input type="checkbox" name="sft" value="1" checked> Stage 2 Q&amp;A tuning (SFT)</label>
</fieldset>

<p><button type="submit" style="padding:.4rem .8rem" {{ 'disabled' if busy }}>Plan and start training</button>
{% if busy %}<span class="muted"> <a href="/train/{{ busy }}">{{ busy.replace('_', ' ') }}</a> is training.</span>{% endif %}</p>
</form>
{% if custom %}<h2>Your own topics</h2><ul>{% for slug, j in custom %}<li><a href="/train/{{ slug }}">{{ j.term or slug }}</a>: {{ j.state }} ({{ j.runner or 'kaggle' }})</li>{% endfor %}</ul>{% endif %}
<p>Want AI scope review &amp; dataset suggestions first? <a href="/new">Check scope and data on New domain</a>.</p>"""

TRAIN_JOB = """
<h1>Training: {{ name }}</h1>
<p class="muted">{{ 'Local GPU' if job.runner == 'local' else 'Kaggle notebook' }} <code>{{ job.kernel }}</code>, started {{ job.started }}.
{% if job.state == 'running' %}This page refreshes every 20 seconds; you can close it, training keeps going.{% endif %}</p>
<ol class="steps" aria-live="polite">{% for s in steps %}<li>
 {% if loop.index0 < cur %}✓ {{ s }}
 {% elif loop.index0 == cur and job.state == 'running' %}<span class="spin" aria-hidden="true"></span> <b>{{ s }}</b> <span class="muted">({{ job.detail }})</span>
 {% elif loop.index0 == cur %}<span class="fail">✗ {{ s }}</span>
 {% else %}<span class="muted">○ {{ s }}</span>{% endif %}</li>{% endfor %}</ol>
{% if job.error %}<p class="fail" role="alert">{{ job.error }}</p>{% endif %}
{% if job.metrics %}<table><thead><tr><th scope="col"></th><th scope="col">{{ 'Held-out validation ppl' if job.eval_mode == 'heldout_val' else 'Topic answer ppl' }}</th><th scope="col">General ppl</th></tr></thead><tbody>
 <tr><th scope="row">Base {{ (job.base_model or 'Qwen/Qwen3-1.7B').split('/')[-1] }}</th><td class="num">{{ '%.2f' % job.metrics.base.answer_ppl }}</td><td class="num">{{ '%.2f' % job.metrics.base.general_ppl }}</td></tr>
 <tr><th scope="row">With adapter</th><td class="num">{{ '%.2f' % job.metrics.adapted.answer_ppl }}</td><td class="num">{{ '%.2f' % job.metrics.adapted.general_ppl }}</td></tr>
</tbody></table><p>{{ job.test_questions }} {{ 'validation docs' if job.eval_mode == 'heldout_val' else 'test questions' }}{% if job.sft_examples %} · {{ job.sft_examples }} Q&amp;A SFT pairs{% endif %}. {% if job.keep %}<span class="pass">Kept: live on <a href="/ask">Ask</a>.</span>
{% else %}<span class="fail">Discarded</span>: it didn't beat the base model, or general English got more than 10% worse.{% endif %}</p>{% endif %}
{% if job.log_tail %}<details {{ 'open' if job.state == 'running' or job.state == 'failed' }}><summary>Live training log (last 20 lines)</summary><pre>{{ job.log_tail }}</pre></details>{% endif %}
<p><a href="/train">Back to topics</a>{% if job.state in ('failed', 'discarded') %} (you can start it again there){% endif %}</p>"""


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

            train_mod.start(
                slug, term=term, test=test_word, audience=audience,
                upload=up_path, upload_mode=up_mode, runner=runner,
                use_pubmed=use_pubmed, use_medlineplus=use_medlineplus,
                hf_dataset=hf_dataset, hf_column=hf_column,
                n=n, epochs=epochs, ctx=ctx, keywords=keywords,
                sft=(sft and runner == "local"), sft_data=sft_path,
            )
            return redirect(f"/train/{slug}", 303)
        except Exception as e:  # validation error, busy, or runner refused
            error = f"Could not start: {e}"[:300]
    jobs = train_mod.all_jobs()
    custom = [(k, j) for k, j in jobs.items() if k not in train_mod.TOPICS and j]
    body = render_template_string(TRAIN, catalog=train_mod.CATALOG, jobs=jobs, busy=train_mod.busy(), custom=custom,
                                  live=set(ask.topics()), error=error,
                                  has_gpu=train_mod.has_local_gpu(), gpu_name=train_mod.local_gpu_name())
    return render_template_string(LAYOUT, title="Train", body=body)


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
    body = render_template_string(TRAIN_JOB, job=job, name=slug.replace("_", " "), steps=train_mod.steps_for(job), cur=cur)
    page = render_template_string(LAYOUT, title="Training", body=body)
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
    sources_form = "sources_form" in request.form
    use_pubmed = ("use_pubmed" in request.form) if sources_form else True
    use_medlineplus = ("use_medlineplus" in request.form) if sources_form else True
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
                        runner=runner, use_pubmed=use_pubmed, use_medlineplus=use_medlineplus, n=n, epochs=epochs,
                        sft=(sft and runner == "local"), sft_data=sft_path if sft_path.is_file() else None)
    except Exception as e:  # busy, or runner refused
        body = render_template_string("<h1>Could not start</h1><p class=\"fail\">{{ e }}</p><p><a href=\"/train\">Train page</a></p>", e=str(e)[:300])
        return render_template_string(LAYOUT, title="Train", body=body)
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
    body = render_template_string(RESULTS, base=d["base"], t=d["targets"], runs=d["runs"], ad=d.get("adapters"))
    return render_template_string(LAYOUT, title="Results", body=body)


@app.route("/docs/<path:name>")
def docs(name):
    path = (DOCS / name).resolve()
    if not path.is_relative_to(DOCS) or path.suffix != ".md" or not path.is_file():  # block ../ escapes
        abort(404)
    html = markdown.markdown(path.read_text(encoding="utf-8"), extensions=["tables", "fenced_code"])
    # links between docs are relative (.md), so they resolve under /docs/ as-is
    return render_template_string(LAYOUT, title=path.stem, body=html)


if __name__ == "__main__":
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 5000)), debug=False)
