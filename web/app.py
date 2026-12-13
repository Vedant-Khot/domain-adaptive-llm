"""Web interface. Pages: Results (more to come: Ask, New domain, Runs).

Run:  python web/app.py   then open http://127.0.0.1:5000
"""
import hmac, json, os, re
from pathlib import Path
import markdown
from flask import Flask, Response, abort, render_template_string, request
import ask
import scope as scope_mod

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
<p class="muted">Green = meets target, red = misses it. Source: <code>results.json</code>.</p>"""


ASK = """
<h1>Ask</h1>
<form method="post">
 <label for="q">Medical question</label><br>
 <input id="q" name="q" value="{{ q }}" maxlength="300" required style="width:70%;padding:.4rem">
 <button type="submit" style="padding:.4rem .8rem">Ask</button>
</form>
<p class="muted">Model: Qwen3-0.6B (base, not yet adapted). Search: BM25 over 19,876 PubMed abstracts.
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
    a = ask.answer(q, sources) if q else ""
    body = render_template_string(ASK, q=q, a=a, sources=sources)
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
 <h2>Data found (verified by code)</h2>
 <table><thead><tr><th scope="col">Source</th><th scope="col">Query / id</th><th scope="col">Found</th><th scope="col">License</th></tr></thead><tbody>
 {% for s in job.sources %}<tr><td>{{ s.source }}</td><td><code>{{ s.query }}</code>{% if s.examples %}<br><span class="muted">{{ s.examples|join(', ') }}</span>{% endif %}</td>
  <td class="{{ 'pass' if s.ok else 'fail' }}">{{ '{:,}'.format(s.count) if s.count is not none else ('exists' if s.ok else 'not found') }}</td><td>{{ s.license or '–' }}</td></tr>{% endfor %}
 </tbody></table>
 <h2>Recipe (rules)</h2>
 <ul>{% for k, v in job.recipe.items() %}<li><b>{{ k }}</b>: {{ '{:,}'.format(v) if v is number and v is not boolean and v > 999 else v }}</li>{% endfor %}</ul>
 {% for w in job.warnings %}<p class="fail">⚠ {{ w }}</p>{% endfor %}
 <form method="post" action="/new/approve"><input type="hidden" name="job" value="{{ job_id }}">
  <button type="submit" style="padding:.4rem .8rem">Approve for training</button></form>
 <p class="muted">Approving saves the job. Training on Kaggle comes in phase 3; Mistral review comes in phase 2.</p>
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
            try:
                sources = scope_mod.find_data(disease, audience)
            except Exception as e:  # source API down: show it instead of a 500
                error = f"Could not reach a data source: {type(e).__name__}. Try again."
            else:
                recipe, warnings = scope_mod.decide(sc, sources)
                path = scope_mod.save_job(sc, sources, recipe, warnings)
                job, job_id = {"sources": sources, "recipe": recipe, "warnings": warnings}, path.stem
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
    body = render_template_string(RESULTS, base=d["base"], t=d["targets"], runs=d["runs"])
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
