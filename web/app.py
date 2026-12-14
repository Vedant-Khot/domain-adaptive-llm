"""Web interface. Pages: Results (more to come: Ask, New domain, Runs).

Run:  python web/app.py   then open http://127.0.0.1:5000
"""
import hmac, json, os, re
from pathlib import Path
import markdown
from flask import Flask, Response, abort, render_template_string, request
import ask
import scope as scope_mod
import llm

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
app = Flask(__name__)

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
</style></head><body>
<nav aria-label="Main"><a href="/">Results</a><a href="/ask">Ask</a><a href="/new">New domain</a><a href="/docs/README.md">Docs</a></nav>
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
 <button type="submit" style="padding:.4rem .8rem">Ask</button>
</form>
<p class="muted">Model: Qwen3-0.6B{% if q %} + {{ topic + ' adapter' if topic else 'no adapter (no trained topic in the question)' }}{% else %}, plus a topic adapter when the question names a trained topic{% endif %}. Search: BM25 over 19,876 PubMed abstracts.
Small model: check the sources. Not medical advice.</p>
{% if q %}
 <h2>Answer</h2><p>{{ a or '(no answer)' }}</p>
 <h2>Sources</h2>
 {% for s in sources %}<details {{ 'open' if loop.first }}><summary>{{ s.split('\\n')[0] }}</summary><p>{{ s }}</p></details>
 {% else %}<p>No matching abstracts.</p>{% endfor %}
{% endif %}"""


@app.route("/ask", methods=["GET", "POST"])
def ask_page():
    q = request.form.get("q", "").strip()[:300]
    sources = ask.index().search(q) if q else []
    topic = ask.route(q) if q else None
    a = ask.answer(q, sources, topic) if q else ""
    body = render_template_string(ASK, q=q, a=a, sources=sources, topic=topic)
    return render_template_string(LAYOUT, title="Ask", body=body)

NEW_FORM = """
<h1>New domain</h1>
<form method="post">
 <p><label for="disease">Disease or topic</label><br>
 <input id="disease" name="disease" value="{{ disease }}" maxlength="80" required placeholder="e.g. type 2 diabetes" style="width:50%;padding:.4rem"></p>
 <fieldset><legend>Audience</legend>
  <label><input type="radio" name="audience" value="patients" {{ 'checked' if audience != 'clinicians' }}> Patients (plain English)</label>
  <label><input type="radio" name="audience" value="clinicians" {{ 'checked' if audience == 'clinicians' }}> Clinicians</label>
 </fieldset>
 <p>Task: question answering</p>
 <button type="submit" style="padding:.4rem .8rem">Find data and recipe</button>
</form>
{% if error %}<p class="fail" role="alert">{{ error }}</p>{% endif %}
{% if job %}
 <h2>Reviewer: scope</h2>
 {% if job.scope_review %}<p><b class="{{ 'pass' if job.scope_review.verdict == 'ok' else 'fail' }}">{{ job.scope_review.verdict }}</b>: {{ job.scope_review.reason }}
  {% if job.scope_review.narrower %}<br>Suggested narrower scope: <i>{{ job.scope_review.narrower }}</i>{% endif %}
  <br><span class="muted">by {{ job.scope_provider }}; search terms used: {{ job.synonyms|join(', ') }}</span></p>
 {% else %}<p class="muted">Reviewer unavailable ({{ job.review_error }}). Rules only.</p>{% endif %}
 <h2>Data found (verified by code)</h2>
 <table><thead><tr><th scope="col">Source</th><th scope="col">Query / id</th><th scope="col">Found</th><th scope="col">License</th></tr></thead><tbody>
 {% for s in job.sources %}<tr><td>{{ s.source }}</td><td><code>{{ s.query }}</code>{% if s.examples %}<br><span class="muted">{{ s.examples|join(', ') }}</span>{% endif %}</td>
  <td class="{{ 'pass' if s.ok else 'fail' }}">{{ '{:,}'.format(s.count) if s.count is not none else ('exists' if s.ok else 'not found') }}</td><td>{{ s.license or '–' }}</td></tr>{% endfor %}
 </tbody></table>
 <h2>Recipe (rules)</h2>
 <ul>{% for k, v in job.recipe.items() %}<li><b>{{ k }}</b>: {{ '{:,}'.format(v) if v is number and v is not boolean and v > 999 else v }}</li>{% endfor %}</ul>
 {% for w in job.warnings %}<p class="fail">⚠ {{ w }}</p>{% endfor %}
 {% if job.recipe_review %}<h2>Reviewer: recipe</h2>
  <p><b class="{{ 'pass' if job.recipe_review.verdict == 'approve' else 'fail' }}">{{ job.recipe_review.verdict }}</b> <span class="muted">by {{ job.recipe_provider }} (advice only; rules decide)</span></p>
  <ul>{% for r in job.recipe_review.reasons or [] %}<li>{{ r }}</li>{% endfor %}{% for r in job.recipe_review.suggestions or [] %}<li>Suggestion: {{ r }}</li>{% endfor %}</ul>
 {% endif %}
 <form method="post" action="/new/approve"><input type="hidden" name="job" value="{{ job_id }}">
  <button type="submit" style="padding:.4rem .8rem">Approve for training</button></form>
 <p class="muted">Approving saves the job for training.</p>
{% endif %}"""

DISEASE_RE = re.compile(r"[A-Za-z0-9 \-',()]{2,80}")


@app.route("/new", methods=["GET", "POST"])
def new_domain():
    disease = request.form.get("disease", "").strip()
    audience = request.form.get("audience", "patients")
    job = job_id = error = None
    if request.method == "POST":
        if not DISEASE_RE.fullmatch(disease) or audience not in ("patients", "clinicians"):
            error = "Use 2-80 letters, numbers, spaces or - ' , ( ) for the topic."
        else:
            sc = {"disease": disease, "audience": audience, "task": "qa"}
            job = {"scope_review": None, "recipe_review": None, "synonyms": [disease], "review_error": ""}
            try:
                job["scope_review"], job["scope_provider"] = llm.review_scope(disease, audience)
                syn = job["scope_review"].get("synonyms") or []
                job["synonyms"] = [t for t in syn if isinstance(t, str) and DISEASE_RE.fullmatch(t)][:4] or [disease]
            except Exception as e:  # reviewer down or bad output: continue with rules only
                job["review_error"] = str(e)[:120]
            try:
                sources = scope_mod.find_data(disease, audience, job["synonyms"])
            except Exception as e:  # source API down: show it instead of a 500
                error, job = f"Could not reach a data source: {type(e).__name__}. Try again.", None
            else:
                recipe, warnings = scope_mod.decide(sc, sources)
                if job["scope_review"]:
                    try:
                        job["recipe_review"], job["recipe_provider"] = llm.review_recipe(sc, sources, recipe, warnings)
                    except Exception:
                        pass
                path = scope_mod.save_job(sc, sources, recipe, warnings, reviews={k: job.get(k) for k in
                    ("scope_review", "scope_provider", "recipe_review", "recipe_provider", "review_error")})
                job.update(sources=sources, recipe=recipe, warnings=warnings)
                job_id = path.stem
    body = render_template_string(NEW_FORM, disease=disease, audience=audience, job=job, job_id=job_id, error=error)
    return render_template_string(LAYOUT, title="New domain", body=body)


@app.route("/new/approve", methods=["POST"])
def approve_job():
    job_id = request.form.get("job", "")
    path = scope_mod.JOBS / f"{job_id}.json"
    if not re.fullmatch(r"[a-z0-9-]{1,60}", job_id) or not path.is_file():
        abort(404)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["status"] = "approved"
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    body = f"<h1>Approved</h1><p>Job <code>{job_id}</code> is approved and saved in <code>jobs/{job_id}.json</code>. Training starts in phase 3.</p>"
    return render_template_string(LAYOUT, title="Approved", body=body)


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
