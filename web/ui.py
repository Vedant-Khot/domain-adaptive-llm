"""HTML templates and responsive CSS (clinical light + dark toggle) for web/app.py."""

LAYOUT = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{ title }} · Domain-Adaptive LLM</title>
<script>
(function(){var t=localStorage.getItem('theme')||(matchMedia('(prefers-color-scheme:dark)').matches?'dark':'light');document.documentElement.dataset.theme=t;})();
</script>
<style>
 :root{
  --bg:#f6f8fb;--surface:#ffffff;--surface-2:#f1f5f9;--border:#dde3ec;--text:#0f172a;--muted:#5b677a;
  --accent:#0f766e;--accent-2:#0d9488;--accent-soft:#ccfbf1;--accent-text:#0f766e;
  --pass:#0a6b2e;--pass-bg:#dcfce7;--fail:#a4161a;--fail-bg:#fee2e2;--warn:#92400e;--warn-bg:#fef3c7;
  --code-bg:#f1f5f9;--term-bg:#0f172a;--term-text:#e2e8f0;--shadow:0 1px 3px rgba(15,23,42,.06);
 }
 [data-theme="dark"]{
  --bg:#0b1120;--surface:#111827;--surface-2:#1e293b;--border:#293548;--text:#e5e7eb;--muted:#94a3b8;
  --accent:#2dd4bf;--accent-2:#14b8a6;--accent-soft:rgba(45,212,191,.14);--accent-text:#5eead4;
  --pass:#4ade80;--pass-bg:rgba(74,222,128,.14);--fail:#f87171;--fail-bg:rgba(248,113,113,.14);
  --warn:#fbbf24;--warn-bg:rgba(251,191,36,.14);--code-bg:#1e293b;--term-bg:#020617;--term-text:#cbd5e1;
  --shadow:0 2px 6px rgba(0,0,0,.35);
 }
 *{box-sizing:border-box}
 body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;margin:0;background:var(--bg);color:var(--text);line-height:1.55}
 a{color:var(--accent-text);text-decoration:none} a:hover{text-decoration:underline}
 header{position:sticky;top:0;z-index:20;background:var(--surface);border-bottom:1px solid var(--border);backdrop-filter:blur(8px)}
 .nav-wrap{max-width:1160px;margin:0 auto;padding:.7rem 1.25rem;display:flex;align-items:center;justify-content:space-between;gap:1rem;flex-wrap:wrap}
 .brand{font-weight:700;font-size:1rem;color:var(--text);display:flex;align-items:center;gap:.5rem}
 .brand-dot{width:.65rem;height:.65rem;border-radius:50%;background:var(--accent-2);display:inline-block}
 nav{display:flex;align-items:center;gap:.35rem;flex-wrap:wrap}
 nav a{padding:.38rem .75rem;border-radius:8px;font-weight:500;font-size:.92rem;color:var(--muted)}
 nav a:hover{background:var(--surface-2);color:var(--text);text-decoration:none}
 nav a.active{background:var(--accent-soft);color:var(--accent-text);font-weight:600}
 .theme-btn{background:var(--surface-2);color:var(--text);border:1px solid var(--border);border-radius:8px;padding:.35rem .65rem;cursor:pointer;font-size:.85rem}
 main{max-width:1160px;margin:0 auto;padding:1.4rem 1.25rem 3rem}
 h1{font-size:1.65rem;margin:.2rem 0 .6rem;letter-spacing:-.01em}
 h2{font-size:1.18rem;margin:1.35rem 0 .6rem}
 .card{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:1.1rem 1.25rem;margin:1rem 0;box-shadow:var(--shadow)}
 .grid{display:grid;gap:1rem}
 .kpi-grid{grid-template-columns:repeat(auto-fit,minmax(200px,1fr))}
 .two-col{grid-template-columns:repeat(auto-fit,minmax(320px,1fr))}
 .kpi{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:.95rem 1.1rem;box-shadow:var(--shadow)}
 .kpi-label{font-size:.8rem;text-transform:uppercase;letter-spacing:.04em;color:var(--muted);font-weight:600}
 .kpi-val{font-size:1.55rem;font-weight:700;margin:.2rem 0;font-variant-numeric:tabular-nums}
 .kpi-sub{font-size:.84rem;color:var(--muted)}
 .table-wrap{overflow-x:auto}
 table{border-collapse:collapse;width:100%;margin:.5rem 0;font-size:.93rem}
 th,td{border-bottom:1px solid var(--border);padding:.55rem .7rem;text-align:left;vertical-align:top}
 thead th{background:var(--surface-2);font-size:.82rem;text-transform:uppercase;letter-spacing:.03em;color:var(--muted);border-top:1px solid var(--border)}
 tbody tr:hover{background:var(--surface-2)}
 td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
 .pass{color:var(--pass);font-weight:600} .fail{color:var(--fail);font-weight:600} .muted{color:var(--muted);font-size:.92rem}
 .pill{display:inline-block;padding:.15rem .55rem;border-radius:999px;font-size:.78rem;font-weight:600;background:var(--surface-2);color:var(--muted)}
 .pill-pass{background:var(--pass-bg);color:var(--pass)} .pill-fail{background:var(--fail-bg);color:var(--fail)}
 .pill-warn{background:var(--warn-bg);color:var(--warn)} .pill-accent{background:var(--accent-soft);color:var(--accent-text)}
 .row{display:flex;gap:.6rem;flex-wrap:wrap;align-items:center}
 input[type=text],input[type=search],input:not([type]),select{background:var(--bg);color:var(--text);border:1px solid var(--border);border-radius:8px;padding:.48rem .65rem;font-size:.95rem}
 input:focus,select:focus{outline:2px solid var(--accent-2);outline-offset:1px}
 button,.btn{background:var(--accent);color:#fff;border:none;border-radius:8px;padding:.5rem 1rem;font-weight:600;font-size:.93rem;cursor:pointer}
 button:hover,.btn:hover{opacity:.92;text-decoration:none} button:disabled{opacity:.45;cursor:not-allowed}
 .btn-sec{background:var(--surface-2);color:var(--text);border:1px solid var(--border)}
 fieldset{border:1px solid var(--border);border-radius:10px;padding:.85rem 1rem;margin:.85rem 0;background:var(--bg)}
 legend{font-weight:600;padding:0 .4rem;font-size:.92rem}
 .chips{display:flex;gap:.45rem;flex-wrap:wrap;margin:.6rem 0}
 .chip{background:var(--surface-2);color:var(--text);border:1px solid var(--border);border-radius:999px;padding:.28rem .7rem;font-size:.83rem;font-weight:500;cursor:pointer}
 .chip:hover{border-color:var(--accent-2);color:var(--accent-text)}
 .answer-box{font-size:1.03rem;line-height:1.65;white-space:pre-wrap}
 .source-card{border:1px solid var(--border);border-radius:10px;padding:.75rem .95rem;margin:.6rem 0;background:var(--bg)}
 .source-card summary{cursor:pointer;font-weight:600}
 .source-card p{margin:.55rem 0 0;font-size:.9rem;color:var(--muted)}
 code{background:var(--code-bg);padding:.12rem .35rem;border-radius:5px;font-size:.88em}
 pre{background:var(--term-bg);color:var(--term-text);padding:.85rem 1rem;border-radius:10px;overflow-x:auto;font-size:.84rem;line-height:1.45}
 blockquote{margin:.5rem 0;padding:.5rem .9rem;border-left:3px solid var(--accent-2);background:var(--surface-2);border-radius:0 8px 8px 0}
 .prog-track{height:10px;background:var(--surface-2);border-radius:999px;overflow:hidden;border:1px solid var(--border);margin:.75rem 0}
 .prog-fill{height:100%;background:linear-gradient(90deg,var(--accent),var(--accent-2));transition:width .4s ease}
 ol.steps{list-style:none;padding:0;margin:.75rem 0}
 ol.steps li{padding:.42rem .2rem;border-bottom:1px dashed var(--border);display:flex;align-items:center;gap:.5rem}
 ol.steps li:last-child{border-bottom:none}
 .spin{display:inline-block;width:.9em;height:.9em;border:2px solid var(--accent);border-top-color:transparent;border-radius:50%;animation:spin .9s linear infinite}
 @keyframes spin{to{transform:rotate(360deg)}} @media (prefers-reduced-motion:reduce){.spin{animation:none}}
 .docs-shell{display:grid;grid-template-columns:230px 1fr;gap:1.25rem;align-items:start}
 @media(max-width:780px){.docs-shell{grid-template-columns:1fr}}
 .docs-nav{position:sticky;top:4.3rem}
 .docs-nav a{display:block;padding:.35rem .6rem;border-radius:7px;font-size:.9rem;color:var(--muted)}
 .docs-nav a.active{background:var(--accent-soft);color:var(--accent-text);font-weight:600}
 .alert{padding:.7rem .95rem;border-radius:10px;margin:.75rem 0;border:1px solid var(--border)}
 .alert-fail{background:var(--fail-bg);color:var(--fail);border-color:transparent}
 .alert-warn{background:var(--warn-bg);color:var(--warn);border-color:transparent}
 .alert-pass{background:var(--pass-bg);color:var(--pass);border-color:transparent}
</style></head><body>
<header><div class="nav-wrap">
 <a class="brand" href="/"><span class="brand-dot" aria-hidden="true"></span>Domain-Adaptive LLM</a>
 <nav aria-label="Main">
  <a href="/" class="{{ 'active' if nav == 'results' else '' }}">Results</a>
  <a href="/ask" class="{{ 'active' if nav == 'ask' else '' }}">Ask</a>
  <a href="/train" class="{{ 'active' if nav == 'train' else '' }}">Train</a>
  <a href="/new" class="{{ 'active' if nav == 'new' else '' }}">New domain</a>
  <a href="/learn" class="{{ 'active' if nav == 'learn' else '' }}">Learn</a>
  <a href="/docs/README.md" class="{{ 'active' if nav == 'docs' else '' }}">Docs</a>
  <button type="button" class="theme-btn" id="theme-toggle" aria-label="Toggle dark mode">Theme</button>
 </nav>
</div></header>
<main>{{ body|safe }}</main>
<script>
(function(){
 var b=document.getElementById('theme-toggle');
 function sync(){var d=document.documentElement.dataset.theme==='dark';b.textContent=d?'Light':'Dark';}
 sync();
 b.onclick=function(){var n=document.documentElement.dataset.theme==='dark'?'light':'dark';document.documentElement.dataset.theme=n;localStorage.setItem('theme',n);sync();};
})();
</script>
</body></html>"""

RESULTS = """
<h1>Results Dashboard</h1>
<p class="muted">Perplexity (lower is better), forgetting checks, and live local <code>Qwen3-1.7B</code> topic adapters.</p>

<div class="grid kpi-grid">
 <div class="kpi"><div class="kpi-label">Live 1.7B Adapters</div><div class="kpi-val">{{ live_count }}</div><div class="kpi-sub">Active on <a href="/ask">Ask</a></div></div>
 <div class="kpi"><div class="kpi-label">Training Queue</div><div class="kpi-val">{{ running_topic or 'Idle' }}</div><div class="kpi-sub">{% if running_topic %}<a href="/train/{{ running_topic }}">View progress</a>{% else %}<a href="/train">Start a run</a>{% endif %}</div></div>
 <div class="kpi"><div class="kpi-label">Kept Local Runs</div><div class="kpi-val">{{ kept_local }} / {{ done_local }}</div><div class="kpi-sub">Pass: domain &lt; base, general ≤ +10%</div></div>
 <div class="kpi"><div class="kpi-label">GPT-2 v5 Best</div><div class="kpi-val">22.7 ppl</div><div class="kpi-sub"><span class="pass">(-19%)</span> medical · <span class="fail">(+23%)</span> general</div></div>
</div>

{% if local_jobs %}
<div class="card">
 <h2>Local Qwen3-1.7B Topic Adapters (Live)</h2>
 <p class="muted">Trained locally on your GPU with per-topic hybrid RAG and optional Stage 2 Q&amp;A SFT. <a href="/train">Manage training</a></p>
 <div class="table-wrap"><table>
  <thead><tr><th scope="col">Topic</th><th scope="col">Status</th><th scope="col">Recipe</th><th scope="col" class="num">Test Qs</th><th scope="col" class="num">Domain answer ppl</th><th scope="col" class="num">General ppl</th></tr></thead>
  <tbody>
  {% for j in local_jobs %}<tr>
   <th scope="row"><a href="/train/{{ j.topic }}">{{ j.topic.replace('_', ' ') }}</a></th>
   <td><span class="pill {{ 'pill-pass' if j.state == 'kept' else 'pill-warn' if j.state == 'running' else 'pill-fail' }}">{{ j.state }}</span></td>
   <td>{{ j.n or 20000 }} docs{% if j.sft %} · SFT ({{ j.sft_examples or 0 }}){% endif %}</td>
   {% if j.metrics %}
   <td class="num">{{ j.test_questions }}</td>
   <td class="num">{{ '%.2f' % j.metrics.base.answer_ppl }} → {{ '%.2f' % j.metrics.adapted.answer_ppl }}
    <span class="{{ 'pass' if j.metrics.adapted.answer_ppl < j.metrics.base.answer_ppl else 'fail' }}">({{ '%+.0f%%' % ((j.metrics.adapted.answer_ppl / j.metrics.base.answer_ppl - 1) * 100) }})</span></td>
   <td class="num">{{ '%.2f' % j.metrics.base.general_ppl }} → {{ '%.2f' % j.metrics.adapted.general_ppl }}
    <span class="{{ 'pass' if j.metrics.adapted.general_ppl <= j.metrics.base.general_ppl * 1.10 else 'fail' }}">({{ '%+.0f%%' % ((j.metrics.adapted.general_ppl / j.metrics.base.general_ppl - 1) * 100) }})</span></td>
   {% else %}<td colspan="3" class="muted">{{ j.error or ('in progress (' ~ (j.started or '') ~ ')') }}</td>{% endif %}
  </tr>{% endfor %}
  </tbody>
 </table></div>
</div>
{% endif %}

{% if ad %}
<div class="card">
 <h2>Topic adapters (historical Qwen3-0.6B baseline)</h2>
 <p class="muted">{{ ad.model }}. Keep rule: {{ ad.keep_rule }}. Test: MedQuAD answers (<a href="/docs/experiments/adapters.md">details</a>).</p>
 <div class="table-wrap"><table>
  <thead><tr><th scope="col">Topic</th><th scope="col">Date</th><th scope="col">Status</th><th scope="col" class="num">Test questions</th>
  <th scope="col" class="num">Topic answer ppl</th><th scope="col" class="num">General ppl</th></tr></thead>
  <tbody>
  {% for r in ad.runs %}<tr><th scope="row">{{ r.name }}</th><td>{{ r.date }}</td>
   <td><span class="pill {{ 'pill-pass' if r.status == 'kept' else 'pill-warn' }}">{{ r.status }}</span></td>
   {% if r.answer_ppl %}<td class="num">{{ r.test_questions }}</td>
   <td class="num">{{ r.base_answer_ppl }} → {{ r.answer_ppl }} <span class="{{ 'pass' if r.answer_ppl < r.base_answer_ppl else 'fail' }}">({{ '%+.0f%%' % ((r.answer_ppl / r.base_answer_ppl - 1) * 100) }})</span></td>
   <td class="num">{{ r.base_general_ppl }} → {{ r.general_ppl }} <span class="{{ 'pass' if r.general_ppl <= r.base_general_ppl * 1.10 else 'fail' }}">({{ '%+.0f%%' % ((r.general_ppl / r.base_general_ppl - 1) * 100) }})</span></td>
   {% else %}<td colspan="3" class="muted">{{ r.note }}</td>{% endif %}</tr>{% endfor %}
  </tbody>
 </table></div>
</div>
{% endif %}

<div class="card">
 <h2>Phase 1: GPT-2 Continued Pretraining</h2>
 <p class="muted">Base GPT-2: unseen medical ppl <b>{{ base.unseen_ppl }}</b>, general ppl <b>{{ base.general_ppl }}</b>,
 grammar {{ base.grammar }}, facts {{ base.facts }}.
 Targets: medical ≤ {{ '%+d%%' % (t.unseen_change_max*100) }}, general ≤ {{ '%+d%%' % (t.general_change_max*100) }},
 grammar ≥ {{ t.grammar_min }}/8.</p>
 <div class="table-wrap"><table>
  <thead><tr><th scope="col">Version</th><th scope="col">Date</th><th scope="col">Status</th><th scope="col">Data / training</th>
  <th scope="col" class="num">Unseen medical ppl</th><th scope="col" class="num">General ppl</th><th scope="col">Grammar</th><th scope="col">Facts</th></tr></thead>
  <tbody>
  {% for r in runs %}<tr>
   <th scope="row"><a href="/docs/experiments/{{ r.version }}.md">{{ r.version }}</a></th>
   <td>{{ r.date }}</td><td><span class="pill {{ 'pill-pass' if r.status == 'done' else 'pill-fail' }}">{{ r.status }}</span></td>
   {% if r.status == 'done' %}
   <td>{{ r.model }}<br><span class="muted">{{ r.data }} · {{ r.training }}</span></td>
   <td class="num">{{ r.unseen_ppl }} <span class="{{ 'pass' if r.unseen_ok else 'fail' }}">({{ '%+.0f%%' % (r.unseen_change*100) }})</span></td>
   <td class="num">{{ r.general_ppl }} <span class="{{ 'pass' if r.general_ok else 'fail' }}">({{ '%+.0f%%' % (r.general_change*100) }})</span></td>
   <td>{{ r.grammar or '–' }}</td><td>{{ r.facts or '–' }}</td>
   {% else %}<td colspan="5" class="muted">{{ r.note }}</td>{% endif %}
  </tr>{% endfor %}
  </tbody>
 </table></div>
 <p class="muted">Source: <code>results.json</code>.</p>
</div>"""

ASK = """
<h1>Ask the Domain Assistant</h1>
<div class="card">
 <form method="post" id="ask-form">
  <div class="row">
   <input id="q" name="q" value="{{ q }}" maxlength="300" required placeholder="Ask a question (e.g. What are the treatments for type 2 diabetes?)" style="flex:1;min-width:260px">
   <select id="topic" name="topic" aria-label="Adapter">
    <option value="">Auto (keyword + semantic)</option>
    {% for t in topics %}<option value="{{ t }}" {{ 'selected' if t == pick }}>{{ t.replace('_', ' ') }}</option>{% endfor %}
    <option value="none" {{ 'selected' if pick == 'none' }}>None (base model)</option>
   </select>
   <button type="submit" id="ask-btn">Ask</button>
  </div>
  <div class="row" style="margin-top:.65rem;justify-content:space-between">
   <label class="muted"><input type="checkbox" name="compare" value="1" {{ 'checked' if compare }}> Compare Base vs. Adapter side-by-side</label>
   <span class="muted" id="ask-status"></span>
  </div>
 </form>
 {% if topics %}
 <div class="chips" aria-label="Loaded adapters">
  <span class="muted" style="font-size:.83rem">Loaded adapters ({{ topics|length }}):</span>
  {% for t in topics %}<button type="button" class="chip" onclick="document.getElementById('topic').value=this.dataset.t;" data-t="{{ t }}">{{ t.replace('_', ' ') }}</button>{% endfor %}
 </div>
 {% endif %}
 <div class="chips" aria-label="Sample questions">
  {% for sq in sample_qs %}<button type="button" class="chip" onclick="var i=document.getElementById('q');i.value=this.dataset.q;i.focus();" data-q="{{ sq }}">{{ sq }}</button>{% endfor %}
 </div>
 <p class="muted" style="margin:.4rem 0 0">Model: <b>Qwen3-1.7B</b>{% if q %} · {{ topic + ' adapter' if topic else 'no adapter (no matching topic in the question)' }}{% else %} · {{ topics|length }} compatible adapter(s) loaded{% endif %} · Search: {{ rag_info }}. <span class="muted">Verify important answers against retrieved sources.</span></p>
</div>

{% if q %}
 <div class="row" style="margin:.5rem 0">
  <span class="pill pill-accent">Routing: {{ route_label }}</span>
  <span class="pill">RAG: {{ rag_info }}</span>
  <span class="pill">Sources: {{ sources|length }}</span>
 </div>
 {% if base_a %}
  <div class="grid two-col">
   <div class="card"><h2>With {{ topic.replace('_', ' ') }} adapter</h2><p class="answer-box">{{ a or '(no answer)' }}</p></div>
   <div class="card"><h2>Base Qwen3-1.7B</h2><p class="answer-box">{{ base_a or '(no answer)' }}</p></div>
  </div>
 {% else %}
  <div class="card"><h2>Answer</h2><p class="answer-box">{{ a or '(no answer)' }}</p></div>
 {% endif %}
 <div class="card">
  <h2>Retrieved Sources</h2>
  {% for s in sources %}<details class="source-card" {{ 'open' if loop.first }}><summary>[{{ loop.index }}] {{ s.split('\\n')[0][:120] }}</summary><p>{{ s }}</p></details>
  {% else %}<p class="muted">No matching abstracts found.</p>{% endfor %}
 </div>
{% endif %}
<script>
document.getElementById('ask-form').addEventListener('submit', function(){
 var b=document.getElementById('ask-btn'), s=document.getElementById('ask-status');
 b.disabled=true; b.textContent='Generating...'; s.innerHTML='<span class="spin"></span> Searching RAG &amp; generating answer...';
});
</script>"""

NEW_FORM = """
<h1>New Domain Scope &amp; Data Check</h1>
<div class="card">
<form method="post" enctype="multipart/form-data">
 <p><label for="disease"><b>Topic or domain</b></label><br>
 <input id="disease" name="disease" value="{{ disease }}" maxlength="80" required placeholder="e.g. type 2 diabetes, personal finance, corporate law" style="width:100%;max-width:480px"></p>
 <fieldset><legend>Domain type</legend>
  <label><input type="radio" name="domain_type" value="medical" {{ 'checked' if domain_type != 'general' }}> Medical (PubMed + MedlinePlus)</label>
  <label style="margin-left:1rem"><input type="radio" name="domain_type" value="general" {{ 'checked' if domain_type == 'general' }}> Other domain (e.g. finance, legal, code)</label>
 </fieldset>
 <fieldset><legend>Audience</legend>
  <label><input type="radio" name="audience" value="patients" {{ 'checked' if audience != 'clinicians' }}> Patients (plain English)</label>
  <label style="margin-left:1rem"><input type="radio" name="audience" value="clinicians" {{ 'checked' if audience == 'clinicians' }}> Clinicians</label>
 </fieldset>
 <fieldset><legend>Your own training text (optional)</legend>
  <p class="muted" style="margin-top:0"><label for="upload">File: .txt (blank line between documents), .csv or .jsonl (a "text" column, or "question" + "answer"), up to 50 MB</label><br>
  <input type="file" id="upload" name="upload" accept=".txt,.csv,.jsonl"></p>
  <label><input type="radio" name="upload_mode" value="add" checked> Add to PubMed and MedlinePlus</label>
  <label style="margin-left:1rem"><input type="radio" name="upload_mode" value="only"> Train on my file only</label>
  <p style="margin-bottom:0"><label><input type="checkbox" name="upload_ok" value="1"> The file has <b>no personal or patient data</b>, and I'm allowed to use this text.</label></p>
 </fieldset>
 <button type="submit">Find data and recipe</button>
</form>
</div>
{% if error %}<div class="alert alert-fail" role="alert">{{ error }}</div>{% endif %}
{% if job %}
 {% if job.upload %}<div class="card"><h2>Your file</h2>
  <p>{{ '{:,}'.format(job.upload.docs) }} documents, {{ '{:,}'.format(job.upload.words) }} words,
  {{ 'added to PubMed and MedlinePlus' if job.upload.mode == 'add' else 'used on its own' }}.
  Documents that share a 12-word run with a test answer are removed before training.</p>
  {% for d in job.upload.samples %}<blockquote>{{ d }}…</blockquote>{% endfor %}</div>{% endif %}
 {% if job.corrected_from %}<div class="alert alert-warn">Searched as <b>{{ disease }}</b> (spelling corrected from "{{ job.corrected_from }}").</div>{% endif %}

 <div class="card">
  <h2>Reviewer: scope</h2>
  {% if job.scope_review %}<p><span class="pill {{ 'pill-pass' if job.scope_review.verdict == 'ok' else 'pill-fail' }}">{{ job.scope_review.verdict }}</span> {{ job.scope_review.reason }}
   {% if job.scope_review.narrower %}<br>Suggested narrower scope: <i>{{ job.scope_review.narrower }}</i>
    <form method="post" style="display:inline"><input type="hidden" name="disease" value="{{ job.scope_review.narrower }}">
    <input type="hidden" name="audience" value="{{ audience }}"><button type="submit" class="btn-sec" style="padding:.25rem .6rem;margin-left:.4rem">Use this scope</button></form>{% endif %}
   <br><span class="muted">by {{ job.scope_provider }}; search terms used: {{ job.synonyms|join(', ') }}</span></p>
  {% else %}<p class="muted">Reviewer unavailable ({{ job.review_error }}). Rules only.</p>{% endif %}
 </div>

 <div class="card">
  <h2>Data found (verified by code)</h2>
  <div class="table-wrap"><table><thead><tr><th scope="col">Source</th><th scope="col">Query / id</th><th scope="col">Found</th><th scope="col">License</th></tr></thead><tbody>
  {% for s in job.sources %}<tr><td>{{ s.source }}</td><td><code>{{ s.query }}</code>{% if s.examples %}<br><span class="muted">{{ s.examples|join(', ') }}</span>{% endif %}</td>
   <td class="{{ 'pass' if s.ok else 'fail' }}">{{ '{:,}'.format(s.count) if s.count is not none else ('exists' if s.ok else 'not found') }}</td><td>{{ s.license or '–' }}</td></tr>{% endfor %}
  </tbody></table></div>
 </div>

 <div class="card">
  <h2>Other datasets (suggestions)</h2>
  <p class="muted">Found by keyword search; not checked and not used for training. Open one to judge it yourself.</p>
  {% if job.suggestions %}<div class="table-wrap"><table><thead><tr><th scope="col">Site</th><th scope="col">Dataset</th><th scope="col">License</th><th scope="col" class="num">Popularity</th>{% if job.can_train %}<th scope="col">Use</th>{% endif %}</tr></thead><tbody>
  {% for d in job.suggestions %}<tr><td>{{ d.site }}</td><td><a href="{{ d.url }}" rel="noopener noreferrer" target="_blank">{{ d.name }}</a></td><td>{{ d.license }}</td><td class="num">{{ d.popularity }}</td>
   {% if job.can_train %}<td>{% if d.site == 'Hugging Face' %}<button type="button" class="btn-sec" style="padding:.22rem .6rem;font-size:.82rem" onclick="var i=document.getElementById('new-hf-dataset');if(i){i.value=this.dataset.hf;i.scrollIntoView({behavior:'smooth',block:'center'});i.focus();}" data-hf="{{ d.name }}">Select dataset</button>{% else %}<span class="muted">Upload file</span>{% endif %}</td>{% endif %}
  </tr>{% endfor %}
  </tbody></table></div>{% else %}<p class="muted">No matching datasets on Hugging Face or Kaggle.</p>{% endif %}
  <p><a href="{{ job.google_url }}" rel="noopener noreferrer" target="_blank">Search Google Dataset Search for "{{ disease }}"</a> (opens in a new tab)</p>
 </div>

 <div class="card">
  <h2>Recipe (rules)</h2>
  <ul>{% for k, v in job.recipe.items() %}<li><b>{{ k }}</b>: {{ '{:,}'.format(v) if v is number and v is not boolean and v > 999 else v }}</li>{% endfor %}</ul>
  {% for w in job.warnings %}<div class="alert alert-warn">⚠ {{ w }}</div>{% endfor %}
  {% if job.recipe_review %}<h3>Reviewer: recipe</h3>
   <p><span class="pill {{ 'pill-pass' if job.recipe_review.verdict == 'approve' else 'pill-fail' }}">{{ job.recipe_review.verdict }}</span> <span class="muted">by {{ job.recipe_provider }} (advice only; rules decide)</span></p>
   <ul>{% for r in job.recipe_review.reasons or [] %}<li>{{ r }}</li>{% endfor %}{% for r in job.recipe_review.suggestions or [] %}<li>Suggestion: {{ r }}</li>{% endfor %}</ul>
  {% endif %}
 </div>

 <div class="card">
 {% if job.can_train %}
  <form method="post" action="/new/start"><input type="hidden" name="job" value="{{ job_id }}"><input type="hidden" name="sources_form" value="1">
   <fieldset><legend>Where &amp; what to train</legend>
    <label><input type="radio" name="runner" value="local" {{ 'checked' if has_gpu else 'disabled' }}> Local GPU{% if gpu_name %} ({{ gpu_name }}){% else %} (none detected){% endif %}</label>
    <label style="margin-left:1rem"><input type="radio" name="runner" value="kaggle" {{ 'checked' if not has_gpu }}> Kaggle (cloud GPU)</label><br>
    <div class="row" style="margin-top:.55rem">
     {% if domain_type != 'general' %}
     <label><input type="checkbox" name="use_pubmed" value="1" checked> PubMed abstracts</label>
     {% if audience == 'patients' %}<label><input type="checkbox" name="use_medlineplus" value="1" checked> MedlinePlus plain-English pages</label>{% endif %}
     <label>Max abstracts <select name="n"><option value="2000">2,000 (fast)</option><option value="5000">5,000</option><option value="20000" selected>20,000 (full)</option></select></label>
     {% endif %}
     <input type="text" id="new-hf-dataset" name="hf_dataset" placeholder="Hugging Face dataset (e.g. gbharti/finance-alpaca)" style="flex:1;min-width:240px">
     <label>Epochs <select name="epochs"><option value="1" selected>1</option><option value="2">2</option><option value="3">3</option></select></label>
     <label><input type="checkbox" name="sft" value="1" checked> Stage 2 Q&amp;A tuning (SFT)</label>
    </div>
   </fieldset>
   <button type="submit">Start training</button>
  </form>
  <p class="muted">Test questions: MedQuAD questions containing "{{ job.test_word }}" (or a 10% held-out split if fewer than 10 match).
  {% if audience == 'patients' %}Plain-English MedlinePlus pages can be included alongside abstracts.{% endif %}</p>
 {% else %}<div class="alert alert-fail">Not trainable as is: {{ job.why_not }}</div>{% endif %}
 </div>
{% endif %}"""

TRAIN = """
<h1>Train a Topic Adapter</h1>
<p class="muted">Choose a topic and what data to train on (LoRA on <code>Qwen3-1.7B</code>). A kept adapter goes live on <a href="/ask">Ask</a> automatically.</p>
{% if error %}<div class="alert alert-fail" role="alert">{{ error }}</div>{% endif %}
<form method="post" enctype="multipart/form-data">
<input type="hidden" name="sources_form" value="1">
<div class="card">
 <div class="table-wrap"><table><caption class="muted">One run at a time. Catalog topics have MedQuAD test questions; custom topics fall back to a 10% validation split if needed.</caption>
 <thead><tr><th scope="col">Choose</th><th scope="col">Topic</th><th scope="col">PubMed search</th><th scope="col" class="num">Test Qs</th><th scope="col">Status &amp; Metrics</th></tr></thead>
 <tbody>{% for slug, term, test, n in catalog %}{% set j = jobs[slug] %}<tr>
  <td><input type="radio" name="topic" id="t-{{ slug }}" value="{{ slug }}" {{ 'disabled' if busy }} required></td>
  <th scope="row"><label for="t-{{ slug }}">{{ slug.replace('_', ' ') }}</label></th><td>"{{ term }}"</td><td class="num">{{ n }}</td>
  <td>{% if j %}<a href="/train/{{ slug }}"><span class="pill {{ 'pill-pass' if j.state == 'kept' else 'pill-warn' if j.state == 'running' else 'pill-fail' }}">{{ j.state }}</span></a>
   {% if j.metrics %}<span class="muted"> {{ '%.2f' % j.metrics.base.answer_ppl }}→{{ '%.2f' % j.metrics.adapted.answer_ppl }}</span>{% endif %}
   {% elif slug in live %}<span class="pill pill-pass">live</span>{% else %}<span class="muted">not trained</span>{% endif %}</td>
 </tr>{% endfor %}
 <tr>
  <td><input type="radio" name="topic" id="t-custom" value="__custom__" {{ 'disabled' if busy }} required></td>
  <th scope="row"><label for="t-custom">Custom topic</label></th>
  <td colspan="3">
   <div class="row">
    <input type="text" name="custom_topic" placeholder="e.g. migraine, sleep apnea, cardiology" maxlength="80" style="flex:1;min-width:200px">
    <input type="text" name="keywords" placeholder="routing keywords (optional, comma-separated)" maxlength="120" style="flex:1;min-width:200px">
   </div>
  </td>
 </tr></tbody></table></div>
</div>

<div class="grid two-col">
 <div class="card">
  <h2 style="margin-top:0">What to train on</h2>
  <p>Audience:
   <label><input type="radio" name="audience" value="patients" checked> Patients (plain English)</label>
   <label style="margin-left:.8rem"><input type="radio" name="audience" value="clinicians"> Clinicians</label>
  </p>
  <p>
   <label><input type="checkbox" name="use_pubmed" value="1" checked> PubMed abstracts</label>
   <label style="margin-left:.6rem">Max:
    <select name="n"><option value="2000">2,000 (fast)</option><option value="5000">5,000</option><option value="20000" selected>20,000 (full)</option></select>
   </label><br>
   <label><input type="checkbox" name="use_medlineplus" value="1" checked> MedlinePlus pages (patients, used once)</label>
  </p>
  <p>
   <label for="hf_dataset">Hugging Face dataset (optional):</label><br>
   <div class="row" style="margin-top:.3rem">
    <input id="hf_dataset" name="hf_dataset" placeholder="e.g. keivalya/MedQuad-MedicalQnADataset" style="flex:2;min-width:180px">
    <input name="hf_column" placeholder="text column" style="flex:1;min-width:110px">
   </div>
  </p>
  <p style="margin-bottom:0">
   <label for="train-upload">Upload your own file (.txt, .csv, .jsonl):</label><br>
   <input type="file" id="train-upload" name="upload" accept=".txt,.csv,.jsonl" style="margin:.35rem 0"><br>
   <label><input type="radio" name="upload_mode" value="add" checked> Add to selected sources</label>
   <label style="margin-left:.8rem"><input type="radio" name="upload_mode" value="only"> Train on file only</label><br>
   <label><input type="checkbox" name="upload_ok" value="1"> No personal/patient data, and allowed to use.</label>
  </p>
 </div>

 <div class="card">
  <h2 style="margin-top:0">Where &amp; how to train</h2>
  <p>
   <label><input type="radio" name="runner" value="local" {{ 'checked' if has_gpu else 'disabled' }}> Local GPU{% if gpu_name %} ({{ gpu_name }}){% else %} (none detected){% endif %}</label><br>
   <label><input type="radio" name="runner" value="kaggle" {{ 'checked' if not has_gpu }}> Kaggle (cloud GPU)</label>
  </p>
  <div class="row">
   <label>Epochs: <select name="epochs"><option value="1" selected>1</option><option value="2">2</option><option value="3">3</option></select></label>
   <label>Context: <select name="ctx"><option value="512" selected>512</option><option value="256">256</option></select></label>
  </div>
  <p><label><input type="checkbox" name="sft" value="1" checked> Stage 2 Q&amp;A tuning (SFT)</label></p>
  <div class="row" style="margin-top:1rem">
   <button type="submit" {{ 'disabled' if busy }}>Plan and start training</button>
   {% if busy %}<span class="muted"><a href="/train/{{ busy }}">{{ busy.replace('_', ' ') }}</a> is training.</span>{% endif %}
  </div>
 </div>
</div>
</form>

{% if custom %}<div class="card"><h2>Your own topics</h2><ul>{% for slug, j in custom %}<li><a href="/train/{{ slug }}">{{ j.term or slug }}</a>: <span class="pill">{{ j.state }}</span> ({{ j.runner or 'kaggle' }})</li>{% endfor %}</ul></div>{% endif %}
<p class="muted">Want AI scope review &amp; dataset suggestions first? <a href="/new">Check scope and data on New domain</a> · <a href="/learn/training">How training, parameters &amp; evals work</a>.</p>"""

TRAIN_JOB = """
<h1>Training: {{ name }}</h1>
<div class="card">
 <div class="row" style="justify-content:space-between">
  <span class="muted">{{ 'Local GPU' if job.runner == 'local' else 'Kaggle notebook' }} <code>{{ job.kernel }}</code> · started {{ job.started }}</span>
  <span class="pill {{ 'pill-pass' if job.state == 'kept' else 'pill-warn' if job.state == 'running' else 'pill-fail' }}">{{ job.state }}</span>
 </div>
 {% if job.state == 'running' %}<p class="muted" style="margin:.4rem 0">Auto-refreshes every 20 seconds; you can close this tab and training keeps running.</p>{% endif %}
 <div class="prog-track" role="progressbar" aria-valuenow="{{ pct }}" aria-valuemin="0" aria-valuemax="100"><div class="prog-fill" style="width:{{ pct }}%"></div></div>
 <ol class="steps" aria-live="polite">{% for s in steps %}<li>
  {% if loop.index0 < cur %}<span class="pass">✓</span> <span>{{ s }}</span>
  {% elif loop.index0 == cur and job.state == 'running' %}<span class="spin" aria-hidden="true"></span> <b>{{ s }}</b> <span class="muted">({{ job.detail }})</span>
  {% elif loop.index0 == cur %}<span class="fail">✗</span> <span>{{ s }}</span>
  {% else %}<span class="muted">○ {{ s }}</span>{% endif %}</li>{% endfor %}</ol>
 {% if job.error %}<div class="alert alert-fail" role="alert">{{ job.error }}</div>{% endif %}
</div>

{% if job.metrics %}<div class="card">
 <h2>Evaluation Results</h2>
 <div class="table-wrap"><table><thead><tr><th scope="col"></th><th scope="col" class="num">{{ 'Held-out validation ppl' if job.eval_mode == 'heldout_val' else 'Topic answer ppl' }}</th><th scope="col" class="num">General ppl</th></tr></thead><tbody>
  <tr><th scope="row">Base {{ (job.base_model or 'Qwen/Qwen3-1.7B').split('/')[-1] }}</th><td class="num">{{ '%.2f' % job.metrics.base.answer_ppl }}</td><td class="num">{{ '%.2f' % job.metrics.base.general_ppl }}</td></tr>
  <tr><th scope="row">With adapter</th><td class="num">{{ '%.2f' % job.metrics.adapted.answer_ppl }}</td><td class="num">{{ '%.2f' % job.metrics.adapted.general_ppl }}</td></tr>
 </tbody></table></div>
 <p>{{ job.test_questions }} {{ 'validation docs' if job.eval_mode == 'heldout_val' else 'test questions' }}{% if job.sft_examples %} · {{ job.sft_examples }} Q&amp;A SFT pairs{% endif %}.
 {% if job.keep %}<span class="pass">Kept: live on <a href="/ask">Ask</a>.</span>
 {% else %}<span class="fail">Discarded</span>: it didn't beat the base model, or general English got more than 10% worse.{% endif %}</p>
</div>{% endif %}

{% if job.log_tail %}<div class="card"><details {{ 'open' if job.state == 'running' or job.state == 'failed' }}><summary><b>Live training log</b> (last 20 lines)</summary><pre>{{ job.log_tail }}</pre></details></div>{% endif %}
<p><a href="/train">← Back to topics</a>{% if job.state in ('failed', 'discarded') %} (you can start it again there){% endif %}</p>"""

DOCS_PAGE = """
<div class="docs-shell">
 <aside class="card docs-nav" aria-label="Documentation">
  <b style="display:block;margin-bottom:.5rem">Docs</b>
  {% for label, rel in doc_links %}
   <a href="/docs/{{ rel }}" class="{{ 'active' if rel == current_doc else '' }}">{{ label }}</a>
  {% endfor %}
 </aside>
 <article class="card" style="min-width:0">{{ html|safe }}</article>
</div>"""

LEARN = """
<div class="row" style="margin-bottom:.75rem">
 <a class="pill pill-accent" href="/learn">Architecture &amp; Routing</a>
 <a class="pill" href="/learn/training">Model Training, Parameters &amp; Evals</a>
 <a class="pill" href="/learn/tracer" target="_blank" rel="noopener">Math Tracer ↗</a>
</div>
<h1>How Domain-Adaptive LLM Works &amp; Why</h1>
<p class="muted">A guided walkthrough of the architecture, why each design choice was made, and live interactive labs (0 GPU VRAM used).</p>

<div class="card">
 <h2 style="margin-top:0">1. The Core Problem &amp; Why This Architecture Evolved</h2>
 <p>Small language models lack specialized medical depth—and naive full fine-tuning overwrites general English (<b>catastrophic forgetting</b>). Here is how each phase solved a specific bottleneck:</p>
 <div class="table-wrap"><table>
  <thead><tr><th scope="col">Stage</th><th scope="col">What changed</th><th scope="col">Measured effect</th><th scope="col">Why we moved on</th></tr></thead>
  <tbody>
   <tr><td><b>Phase 1a: GPT-2 v4</b></td><td>Full fine-tuning, 2 epochs, lr <code>5e-5</code>, 1 search</td><td>Unseen medical <code>-12%</code> · General <span class="fail">+44%</span></td><td>Memorized one search slice and forgot general style.</td></tr>
   <tr><td><b>Phase 1b: GPT-2 v5</b></td><td>25-year spread (20k abstracts), 1 epoch, lr <code>2e-5</code></td><td>Unseen medical <span class="pass">-19%</span> · General <span class="fail">+23%</span></td><td>Grammar stayed <code>8/8</code>, proving general PPL rise was <b>style bias</b>—still missed <code>≤+10%</code> target.</td></tr>
   <tr><td><b>Phase 3a: Qwen3-0.6B LoRA</b></td><td>Frozen base + per-topic LoRA (<code>1.7%</code> params)</td><td>Heart failure <span class="pass">-17%</span> · General <span class="pass">-15%</span></td><td>No forgetting! Repeating MedlinePlus <code>×11</code> caused brochure parroting; fixing to <code>×1</code> + 20k gave asthma <span class="pass">-19.2%</span>.</td></tr>
   <tr><td><b>Current: Qwen3-1.7B + SFT + Hybrid RAG</b></td><td><code>1.7B</code> (<code>bf16</code>) + Stage 2 Q&amp;A SFT + Per-topic Hybrid RAG + Semantic routing</td><td>Fits in ~5.5 GB VRAM; cites <code>[1]..[3]</code> directly</td><td>Combines parametric fluency (LoRA + SFT) with verifiable live facts (RAG).</td></tr>
  </tbody>
 </table></div>
</div>

<div class="grid two-col">
 <div class="card">
  <h2 style="margin-top:0">2. Inside LoRA (Why Only 1.7% Trains)</h2>
  <p>Instead of updating all <code>1.7B</code> weights <code>W</code>, LoRA freezes <code>W</code> and learns two tiny low-rank matrices <code>B · A</code> (rank <code>r=16</code>) added in parallel:</p>
  <pre>output = W·x + (α/r) · B(A·x)
  W   : frozen pretrained knowledge (100% preserved)
  B·A : small topic adapter (~20–40 MB, ~1.7% params)</pre>
  <ul>
   <li><b>Why attention + MLP projections?</b> Attention (<code>q,k,v,o</code>) learns which context matters; MLP (<code>gate,up,down</code>) stores domain terminology and associations.</li>
   <li><b>Why one adapter per topic?</b> Each disease keeps its tested score without overwriting earlier topics.</li>
  </ul>
  <p style="margin-bottom:0"><a class="btn" href="/learn/tracer" target="_blank" rel="noopener">Open Interactive Transformer Math Tracer ↗</a></p>
 </div>

 <div class="card">
  <h2 style="margin-top:0">3. How <code>/ask</code> Answers a Question</h2>
  <ol style="padding-left:1.2rem;margin:.4rem 0">
   <li><b>Route (<code>web/ask.py</code>):</b> Picks the right LoRA adapter (see Section 4 below).</li>
   <li><b>Hybrid Retrieve:</b> Searches the active topic's corpus + general PubMed corpus using <b>BM25</b> (exact terms) + <b>Dense Embeddings</b> (synonyms like <i>dyspnea ↔ shortness of breath</i>) fused via <b>Reciprocal Rank Fusion (RRF)</b>.</li>
   <li><b>Swap Adapter:</b> Calls <code>m.set_adapter(topic)</code> in milliseconds (or disables adapters if off-topic).</li>
   <li><b>Grounded Generate:</b> Injects top 3 chunks as <code>[1]..[3]</code> and generates a cited plain-English reply.</li>
  </ol>
 </div>
</div>

<div class="card">
 <h2 style="margin-top:0">4. How Adapter Routing Happens (<code>web/ask.py</code>)</h2>
 <p>All compatible topic LoRAs share <b>one</b> frozen <code>Qwen3-1.7B</code> base model in memory. On every question, <code>route_with_reason()</code> decides which adapter to activate in 4 steps:</p>
 <pre>Question ──► [1. Manual dropdown?] ──yes──► use chosen adapter (or force Base)
                   │ no (Auto)
                   ▼
             [2. Exact whole-word keyword hit in topic.json?] ──yes──► pick top-hit adapter (reason: "keyword")
                   │ no
                   ▼
             [3. Semantic similarity via bge-small ≥ 0.48?] ──yes──► pick closest adapter (reason: "semantic")
                   │ no
                   ▼
             [4. Fallback: Base Qwen3-1.7B + Hybrid RAG (adapters disabled, reason: "none")]</pre>
 <div class="grid two-col">
  <div>
   <h3>Why this two-stage routing works</h3>
   <ul>
    <li><b>Fast exact match first:</b> Whole-word matching (<code>" diabetes "</code>, not partial substrings) costs &lt;1 ms and handles clear disease names deterministically.</li>
    <li><b>Semantic fallback catches synonyms:</b> Queries like <i>"diabetic foot ulcer"</i> or <i>"wheezing with inhaler"</i> miss exact keywords—<code>BAAI/bge-small-en-v1.5</code> compares the question against each topic's <code>description</code> and routes if cosine similarity ≥ <code>0.48</code>.</li>
    <li><b>Safe fallback + base-model filter:</b> Off-topic questions (below <code>0.48</code>) use <code>m.disable_adapter()</code> so a medical adapter never distorts unrelated questions. Adapters trained on older bases (like <code>Qwen3-0.6B</code>) are automatically skipped by <code>topic_profiles()</code>.</li>
   </ul>
  </div>
  <div>
   <h3>Loaded vs. Skipped Adapters on Disk</h3>
   {% if routing_rows %}
   <div class="table-wrap"><table>
    <thead><tr><th scope="col">Adapter</th><th scope="col">Base</th><th scope="col">Keywords</th><th scope="col">Status</th></tr></thead>
    <tbody>{% for r in routing_rows %}<tr>
     <td><b>{{ r.name }}</b></td><td><code>{{ r.base }}</code></td><td class="muted">{{ r.keywords|join(', ') }}</td>
     <td><span class="pill {{ 'pill-pass' if r.active else 'pill-warn' }}">{{ 'active' if r.active else 'skipped (base mismatch)' }}</span></td>
    </tr>{% endfor %}</tbody>
   </table></div>
   {% else %}<p class="muted">No adapters installed in <code>kaggle_out_v5/adapters/</code> for <code>Qwen3-1.7B</code> yet—all questions currently fall back to Base <code>Qwen3-1.7B</code> + Hybrid RAG.</p>{% endif %}
  </div>
 </div>
</div>

<div class="card">
 <h2 style="margin-top:0">5. Worked Example Trace (Predefined): <i>"What causes shortness of breath in asthma?"</i></h2>
 <p class="muted">A concrete step-by-step trace from raw text → tokens → routing → per-topic RAG → LoRA generation, using real numbers from the <code>asthma</code> run.</p>
 <div class="grid two-col">
  <div>
   <h3>Step 1 — BPE Tokenization</h3>
   <div class="chips">
    <span class="pill pill-accent">What #2061</span><span class="pill pill-accent">causes #5640</span>
    <span class="pill pill-accent">short #1790</span><span class="pill pill-accent">ness #1108</span>
    <span class="pill pill-accent">of #286</span><span class="pill pill-accent">breath #8033</span>
    <span class="pill pill-accent">in #287</span><span class="pill pill-accent">asthma #28438</span>
    <span class="pill pill-accent">? #30</span>
   </div>
   <p class="muted">Notice <i>"shortness"</i> splits into <code>short</code> + <code>ness</code> while <i>"asthma"</i> is one token.</p>
   <h3>Step 2 — Adapter Routing</h3>
   <p>Normalized words: <code>['what', 'causes', 'shortness', 'of', 'breath', 'in', 'asthma']</code><br>
   Exact whole-word match on <code>" asthma "</code> → activates <code>asthma</code> adapter (<code>reason="keyword"</code>).</p>
   <h3>Step 3 — LoRA Forward Pass &amp; Output</h3>
   <p><code>m.set_adapter("asthma")</code> adds the ~1.7% trained LoRA delta (<code>answer_ppl 10.46 → 8.45</code>, <code>-19.2%</code>; <code>general_ppl 44.45 → 37.75</code>, <code>-15.1%</code>):</p>
   <blockquote><i>"Shortness of breath is a common symptom in asthma, and it can be caused by various factors. One of the most common causes is the airway inflammation that occurs during asthma attacks..."</i></blockquote>
  </div>
  <div>
   <h3>Step 4 — Why Per-Topic Hybrid RAG Matters</h3>
   <div class="table-wrap"><table>
    <thead><tr><th scope="col">Corpus</th><th scope="col">Top BM25 match (before dense RRF)</th><th scope="col" class="num">Score</th></tr></thead>
    <tbody>
     <tr><td><b>General v5</b></td><td class="muted">Associations between psychological and respiratory distress in post-deployment Veterans.</td><td class="num">24.00</td></tr>
     <tr><td><b>Topic (<code>asthma.txt</code>)</b></td><td><b>What is asthma? Pathophysiology, demographics, and health care costs.</b></td><td class="num">17.02</td></tr>
    </tbody>
   </table></div>
   <p class="muted">General-only search pulls off-topic veteran distress abstracts; searching <code>corpora/asthma.txt</code> first + <code>bge-small</code> dense embeddings (linking <i>shortness of breath ↔ dyspnea</i>) puts exact asthma pathophysiology at <code>[1]</code>.</p>
  </div>
 </div>
</div>

<div class="card">
 <h2 style="margin-top:0">6. Live Interactive Labs (No GPU Model Call)</h2>
 <form method="post" class="grid two-col">
  <div>
   <label for="tok-in"><b>Lab A — BPE Tokenization Inspector</b> <span class="muted">(how models split medical terms)</span></label><br>
   <input id="tok-in" name="tok_text" value="{{ tok_text }}" style="width:100%;margin:.4rem 0" placeholder="e.g. pembrolizumab causes dyspnea in asthma">
   <p class="muted" style="margin:.2rem 0">Rare medical words split into multiple subwords—continued pretraining teaches the model how those pieces co-occur.</p>
   {% if tokens %}
    <div class="chips">{% for piece, tid in tokens %}<span class="pill pill-accent" title="Token ID {{ tid }}">{{ piece|replace(' ', '·') }} <span class="muted">#{{ tid }}</span></span>{% endfor %}</div>
    <p class="muted" style="margin:.3rem 0">Total: <b>{{ tokens|length }}</b> tokens for {{ tok_text.split()|length }} words.</p>
   {% endif %}
  </div>
  <div>
   <label for="sim-q"><b>Lab B — Live Routing &amp; RAG Dry-Run</b> <span class="muted">(instant retrieval trace)</span></label><br>
   <input id="sim-q" name="sim_q" value="{{ sim_q }}" style="width:100%;margin:.4rem 0" placeholder="e.g. What causes wheezing in asthma?">
   {% if sim_ran %}
    <div class="row" style="margin:.4rem 0">
     <span class="pill pill-accent">Routed adapter: {{ sim_topic or 'None (base model)' }}</span>
     <span class="pill">Method: {{ sim_reason }}</span>
     <span class="pill">Chunks: {{ sim_hits|length }}</span>
    </div>
    {% for h in sim_hits %}<details class="source-card"><summary>[{{ loop.index }}] {{ h.split('\\n')[0][:95] }}</summary><p>{{ h[:350] }}…</p></details>
    {% else %}<p class="muted">No matching chunks found in local corpus.</p>{% endfor %}
   {% else %}
    <p class="muted" style="margin:.2rem 0">Tests keyword + semantic routing and BM25/hybrid retrieval without waiting for LLM generation.</p>
   {% endif %}
  </div>
  <div style="grid-column:1 / -1"><button type="submit">Run Interactive Labs</button></div>
 </form>
</div>

<div class="card">
 <h2 style="margin-top:0">7. Understanding Training, Stage 2 SFT &amp; Evaluation Metrics</h2>
 <div class="grid two-col">
  <div>
   <h3>Two-Stage Training (CPT → SFT)</h3>
   <ul>
    <li><b>Stage 1 (CPT):</b> Packs raw PubMed abstracts + MedlinePlus pages (used once, never repeated) into 512-token blocks. Builds domain vocabulary and knowledge.</li>
    <li><b>Stage 2 (Q&amp;A SFT, <code>--sft</code>):</b> Trains on structured <code>(context, question → answer)</code> pairs where prompt tokens are masked with <code>-100</code>—so loss only teaches <i>how to answer and cite <code>[1]</code></i>.</li>
   </ul>
  </div>
  <div>
   <h3>What the Keep-Rule Metrics Mean</h3>
   <ul>
    <li><b>Cross-Entropy Loss:</b> Prediction error on the next token. Falling train + rising val = overfitting.</li>
    <li><b>Perplexity (<code>e^loss</code>):</b> Effective word choices per step (lower = more confident &amp; accurate).</li>
    <li><b><code>answer_ppl</code> &lt; base:</b> Adapter predicts held-out MedQuAD NIH answers better than base.</li>
    <li><b><code>general_ppl</code> ≤ +10%:</b> Prevents catastrophic forgetting on general English.</li>
   </ul>
  </div>
 </div>
 <p style="margin-bottom:0"><a class="btn" href="/learn/training">Open Full Model Training, Parameters &amp; Evals Guide →</a></p>
</div>"""

TRAINING_GUIDE = """
<div class="row" style="margin-bottom:.75rem">
 <a class="pill" href="/learn">Architecture &amp; Routing</a>
 <a class="pill pill-accent" href="/learn/training">Model Training, Parameters &amp; Evals</a>
 <a class="pill" href="/learn/tracer" target="_blank" rel="noopener">Math Tracer ↗</a>
</div>
<h1>Model Training Pipeline, Parameters, Evals &amp; Tests</h1>
<p class="muted">Everything that happens inside <code>train_lora.py</code>, what every hyperparameter controls, how perplexity &amp; keep-gates work, and what the automated test suite verifies.</p>

<div class="card">
 <h2 style="margin-top:0">1. Complete Training Flow / Pipeline</h2>
 <pre>1. COLLECT    prepare_pubmed.py (2000–2024, medline[sb]) + MedlinePlus (once) + optional HF / upload
      │
      ▼
2. CLEAN      Deduplicate (dict.fromkeys) · PII regex scan · 12-gram overlap check vs. MedQuAD test answers
      │
      ▼
3. BASELINE   Score Base Qwen3-1.7B BEFORE training → base.answer_ppl + base.general_ppl + 3 greedy samples
      │
      ▼
4. STAGE 1    LoRA Continued Pretraining (CPT): pack docs into 512-token blocks, train 1.7% LoRA params
      │
      ▼
5. STAGE 2    Optional Q&amp;A SFT (--sft): chat-formatted PubMedQA / non-test MedQuAD / Q&amp;A upload (prompt masked -100)
      │
      ▼
6. EVALUATE   Score Adapted → KEEP if answer_ppl &lt; base AND general_ppl ≤ 1.10 × base → install adapter + corpus.txt to /ask</pre>
 <p class="muted" style="margin-bottom:0">Why score <code>BASE</code> on every run? Because each topic has a different MedQuAD question subset (e.g., 236 questions for diabetes vs. 16 for asthma), so comparing adapted vs. base on the exact same test split guarantees a fair measurement.</p>
</div>

<div class="card">
 <h2 style="margin-top:0">2. Training Config &amp; Parameters Explained</h2>
 <div class="table-wrap"><table>
  <thead><tr><th scope="col">Parameter</th><th scope="col">Default here</th><th scope="col">What it does</th><th scope="col">What happens if too low / too high</th></tr></thead>
  <tbody>
   <tr><td><b>Base Model (<code>MODEL</code>)</b></td><td><code>Qwen/Qwen3-1.7B</code></td><td>Frozen pretrained backbone (<code>bfloat16</code>)</td><td>Smaller (<code>0.6B</code>): weaker reasoning. Larger (<code>4B+</code>): needs QLoRA / more VRAM.</td></tr>
   <tr><td><b>LoRA Rank (<code>r</code>)</b></td><td><code>16</code></td><td>Width of trainable low-rank matrices <code>B·A</code></td><td>Too low (<code>4</code>): under-learns domain terms. Too high (<code>64</code>): overfits small corpora, larger files.</td></tr>
   <tr><td><b>LoRA Alpha (<code>lora_alpha</code>)</b></td><td><code>32</code></td><td>Scales adapter update by <code>alpha / r = 2.0</code></td><td>Controls how strongly LoRA deltas shift base activations.</td></tr>
   <tr><td><b>Target Modules</b></td><td><code>q,k,v,o + gate,up,down</code></td><td>Adapts both Attention and MLP layers (~1.7% params)</td><td>Attention-only saves a little memory; including MLP stores domain facts better.</td></tr>
   <tr><td><b>LoRA Dropout</b></td><td><code>0.05</code></td><td>Randomly drops 5% of LoRA activations during training</td><td>Reduces memorization when training documents are narrow.</td></tr>
   <tr><td><b>Learning Rate (<code>lr</code>)</b></td><td><code>2e-4</code> (CPT), <code>1e-4</code> (SFT)</td><td>Step size for optimizer updates (cosine decay)</td><td>Too high: spikes loss &amp; forgetting. Too low (<code>1e-5</code>): 1 epoch barely moves LoRA weights.</td></tr>
   <tr><td><b>Warmup Steps</b></td><td><code>3%</code> CPT / <code>5%</code> SFT</td><td>Gradually ramps LR from 0 to target LR at the start</td><td>Prevents large initial random-B/A gradients from destabilizing training.</td></tr>
   <tr><td><b>Epochs</b></td><td><code>1</code></td><td>Full passes over the packed training blocks</td><td>More epochs (<code>2–3</code>) help tiny datasets, but increase memorization and general forgetting.</td></tr>
   <tr><td><b>Effective Batch</b></td><td><code>2 × 8 = 16</code></td><td>2 sequences/GPU step × 8 grad-accum steps = 8,192 tokens/update</td><td>Larger micro-batch risks OOM on 16 GB VRAM; accumulation keeps updates smooth at ~5.5 GB VRAM.</td></tr>
   <tr><td><b>Context Length (<code>ctx</code>)</b></td><td><code>512</code></td><td>Tokens per packed training block</td><td><code>256</code> is faster &amp; uses less VRAM; <code>512</code> captures full abstracts + Q&amp;A context.</td></tr>
   <tr><td><b>Dataset Cap (<code>n</code>)</b></td><td><code>20,000</code> abstracts</td><td>Spread evenly across 2000–2024 (~800/year)</td><td><code>5,000</code> (~211 steps) under-trained asthma; <code>20,000</code> (~850 steps) achieved <code>-19.2%</code>.</td></tr>
   <tr><td><b>Gradient Checkpointing</b></td><td><code>True</code> (CUDA)</td><td>Recomputes activations on backward pass instead of storing all</td><td>~20% slower step time, cuts <code>1.7B</code> VRAM usage to ~5.5 GB safely inside 16 GB.</td></tr>
  </tbody>
 </table></div>
</div>

<div class="grid two-col">
 <div class="card">
  <h2 style="margin-top:0">3. Perplexity (PPL) &amp; Loss Math</h2>
  <p>During training and evaluation, the model predicts the probability of each next token <code>t<sub>i</sub></code> given all previous tokens:</p>
  <pre>Cross-Entropy Loss = -(1/N) · Σ log P(t_i | t_&lt;i)
Perplexity (PPL)   = exp(Loss)</pre>
  <ul>
   <li><b>Intuition:</b> A perplexity of <code>8.5</code> means that on average, the model is as uncertain as choosing uniformly among <b>8.5 plausible next tokens</b>. Lower is better; <code>1.0</code> means 100% certain.</li>
   <li><b>Why <code>answer_ppl</code> masks the question (<code>-100</code>):</b> In <code>train_lora.py</code>, PyTorch's cross-entropy ignores label <code>-100</code>. We mask the system + user question tokens so <code>answer_ppl</code> (and Stage 2 SFT loss) measures <b>only how well the model predicts the medical answer</b>, not the question text.</li>
   <li><b>Two test modes:</b>
    <ul>
     <li><code>medquad</code>: When ≥ 10 MedQuAD NIH questions match the topic (up to 150 held-out questions).</li>
     <li><code>heldout_val</code>: Automatic 10% held-out document split when a custom/non-medical topic has &lt; 10 MedQuAD matches.</li>
    </ul>
   </li>
  </ul>
 </div>

 <div class="card">
  <h2 style="margin-top:0">4. Evals &amp; Keep/Discard Gate</h2>
  <ul>
   <li><b>Domain check (<code>answer_ppl</code>):</b> Must strictly improve over the base model (<code>adapted &lt; base</code>).</li>
   <li><b>Forgetting check (<code>general_ppl</code>):</b> Scored on out-of-domain English (<code>data/general/the-verdict.txt</code>). Allowed to rise at most <b>+10%</b> (<code>adapted &lt; 1.10 × base</code>). On kept LoRA runs, general PPL typically stays flat or improves slightly.</li>
   <li><b>Qualitative samples:</b> Greedy generations (<code>do_sample=False</code>) for 3 test questions are saved in <code>metrics.json</code> to catch brochure parroting or repetition that perplexity alone misses.</li>
   <li><b>Anti-leakage filter:</b> Any MedlinePlus page, HF row, or user upload sharing a <b>12-word sequence</b> with any MedQuAD test answer is stripped before training so the score stays honest.</li>
  </ul>
 </div>
</div>

<div class="card">
 <h2 style="margin-top:0">5. Automated Tests vs. Model Evals</h2>
 <p class="muted">We separate <b>code correctness tests</b> (<code>pytest</code>, fast ~10s, run after every edit) from <b>model quality evals</b> (run at the end of every training job).</p>
 <div class="grid two-col">
  <div>
   <h3>Core PyTorch Tests (<code>tests/test_components.py</code>)</h3>
   <ul>
    <li><b>Causal Mask Gradient Proof:</b> Computes loss at token <code>t=0</code> and asserts gradients w.r.t. future tokens <code>t&gt;0</code> equal <b>exactly <code>0.0</code></b> (mathematically proving zero future-token leakage).</li>
    <li><b>Target Shift:</b> Verifies <code>GPTDataset</code> shifts targets by 1 token (<code>x[1:] == y[:-1]</code>).</li>
    <li><b>LayerNorm, FFN, Blocks, Sampling:</b> Checks shapes, zero-mean/unit-variance normalization, greedy &amp; top-k/top-p decoding, and cross-entropy loss.</li>
   </ul>
  </div>
  <div>
   <h3>Pipeline &amp; Web Tests (<code>tests/test_web.py</code>)</h3>
   <ul>
    <li><b>Hybrid RAG &amp; Routing:</b> Verifies chunking, BM25 + dense RRF synonym retrieval, whole-word keyword vs. semantic routing, and filtering out older <code>0.6B</code> adapters.</li>
    <li><b>Stage 2 SFT &amp; Uploads:</b> Checks CSV/JSONL Q&amp;A parsing, PII regex blocking (emails, phones, SSN, MRN, DOB), and <code>-100</code> prompt masking in SFT batches.</li>
    <li><b>Runner &amp; Security:</b> Tests local GPU + Kaggle state machines, missing-token <code>SystemExit</code> guard, HTTP Basic auth, and path-traversal blocking on <code>/docs/</code>.</li>
   </ul>
  </div>
 </div>
 <p style="margin-bottom:0">Run locally anytime: <code>.\\.venv\\Scripts\\python.exe -m pytest -q tests</code></p>
</div>"""
