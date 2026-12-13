"""Web interface. Pages: Results (more to come: Ask, New domain, Runs).

Run:  python web/app.py   then open http://127.0.0.1:5000
"""
import hmac, json, os
from pathlib import Path
import markdown
from flask import Flask, Response, abort, render_template_string, request
import ask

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
<nav aria-label="Main"><a href="/">Results</a><a href="/ask">Ask</a><a href="/docs/README.md">Docs</a></nav>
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
<p class="muted">Model: v5 GPT-2 (124M), medical-adapted. Search: BM25 over 19,876 PubMed abstracts.
The model is small and often wrong. Rely on the sources, not the answer.</p>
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
