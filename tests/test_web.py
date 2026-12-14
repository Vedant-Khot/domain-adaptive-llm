import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "web"))
from app import app  # noqa: E402

client = app.test_client()


def test_results_page_shows_runs_and_target_colours():
    html = client.get("/").get_data(as_text=True)
    assert "v5" in html and "22.7" in html
    assert 'class="pass">(-19%)' in html   # v5 medical meets target
    assert 'class="fail">(+23%)' in html   # v5 general misses target


def test_docs_render_and_block_escapes():
    assert client.get("/docs/experiments/v5.md").status_code == 200
    assert client.get("/docs/../results.json").status_code == 404
    assert client.get("/docs/..%2Fadapt.py").status_code == 404


def test_bm25_ranks_matching_doc_first():
    import ask
    bm = ask.BM25(["Insulin and the pancreas", "Asthma affects the lungs", "Diabetes insulin therapy outcomes"])
    assert bm.search("asthma lungs", k=1) == ["Asthma affects the lungs"]
    assert bm.search("zzz") == []


def test_ask_page_shows_answer_and_sources(monkeypatch):
    import ask
    monkeypatch.setattr(ask, "index", lambda: ask.BM25(["Metformin\nMetformin treats type 2 diabetes."]))
    monkeypatch.setattr(ask, "answer", lambda q, s, t=None: "fake answer")
    html = client.post("/ask", data={"q": "what does metformin treat"}).get_data(as_text=True)
    assert "fake answer" in html and "Metformin treats type 2 diabetes." in html
    assert client.get("/ask").status_code == 200


def test_password_required_when_set(monkeypatch):
    import base64
    monkeypatch.setenv("APP_PASSWORD", "s3cret")
    assert client.get("/").status_code == 401
    bad = base64.b64encode(b"u:wrong").decode()
    assert client.get("/", headers={"Authorization": f"Basic {bad}"}).status_code == 401
    good = base64.b64encode(b"u:s3cret").decode()
    assert client.get("/", headers={"Authorization": f"Basic {good}"}).status_code == 200


def _src(pubmed, lic="not stated"):
    return [{"source": "PubMed abstracts", "query": "q", "count": pubmed, "license": "x", "ok": True},
            {"source": "HF a/b", "query": "a/b", "count": None, "license": lic, "ok": True}]


def test_decide_rules():
    import scope
    r, w = scope.decide({}, _src(500))
    assert r["skip_training"] and any("RAG only" in x for x in w)
    r, w = scope.decide({}, _src(300_000, lic="mit"))
    assert not r["skip_training"] and r["train_docs"] == 20000 and any("broad" in x for x in w)
    r, w = scope.decide({}, _src(50_000))
    assert w == ["Some datasets state no license: check before training on them."]


def test_new_domain_flow(monkeypatch, tmp_path):
    import json, scope
    monkeypatch.setattr(scope, "JOBS", tmp_path)
    monkeypatch.setattr(scope, "find_data", lambda d, a, syn=(): _src(50_000, lic="mit"))
    import llm
    monkeypatch.setattr(llm, "review_scope", lambda d, a: ({"verdict": "ok", "reason": "single disease", "narrower": None,
                        "synonyms": ["type 2 diabetes", "T2DM", "<bad>"]}, "mistral"))
    monkeypatch.setattr(llm, "review_recipe", lambda *x: ({"verdict": "approve", "reasons": ["fine"], "suggestions": []}, "mistral"))
    html = client.post("/new", data={"disease": "type 2 diabetes", "audience": "patients"}).get_data(as_text=True)
    assert "50,000" in html and "Qwen/Qwen3-0.6B" in html and "Approve for training" in html
    assert "single disease" in html and "type 2 diabetes, T2DM" in html and "&lt;bad&gt;" not in html
    assert json.loads((tmp_path / "type-2-diabetes-patients.json").read_text())["status"] == "awaiting approval"
    client.post("/new/approve", data={"job": "type-2-diabetes-patients"})
    assert json.loads((tmp_path / "type-2-diabetes-patients.json").read_text())["status"] == "approved"


def test_new_domain_rejects_bad_input():
    html = client.post("/new", data={"disease": "<script>", "audience": "patients"}).get_data(as_text=True)
    assert "Use 2-80 letters" in html and "<script>" not in html.split("</form>")[0].split("value=")[1][:20]
    assert client.post("/new/approve", data={"job": "../results"}).status_code == 404


def test_reviewer_falls_back_to_mistral(monkeypatch):
    import io, json, llm
    monkeypatch.setenv("MISTRAL_API_KEY", "m"); monkeypatch.setenv("GROQ_API_KEY", "g")
    monkeypatch.setattr(llm, "ENV_FILE", llm.ENV_FILE.with_name("no-such.env"))
    calls = []

    def fake(req, timeout):
        calls.append(req.full_url)
        if "groq" in req.full_url:
            raise TimeoutError
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": '{"verdict": "ok"}'}}]}).encode())
    monkeypatch.setattr(llm.urllib.request, "urlopen", fake)
    assert llm.ask_json("s", "u") == ({"verdict": "ok"}, "mistral") and len(calls) == 2


def test_new_domain_works_without_reviewer(monkeypatch, tmp_path):
    import llm, scope
    monkeypatch.setattr(scope, "JOBS", tmp_path)
    monkeypatch.setattr(scope, "find_data", lambda d, a, syn=(): _src(50_000, lic="mit"))
    def down(*a):
        raise RuntimeError("all reviewers failed")
    monkeypatch.setattr(llm, "review_scope", down)
    html = client.post("/new", data={"disease": "asthma", "audience": "patients"}).get_data(as_text=True)
    assert "Reviewer unavailable" in html and "Approve for training" in html


def test_route_picks_adapter_by_keyword(tmp_path, monkeypatch):
    import ask, json
    for name, kws in [("diabetes", ["diabetes", "metformin", "insulin"]), ("asthma", ["asthma", "inhaler"])]:
        (tmp_path / name).mkdir()
        (tmp_path / name / "topic.json").write_text(json.dumps({"keywords": kws}))
    monkeypatch.setattr(ask, "ADAPTERS", tmp_path)
    ask.topics.cache_clear()
    try:
        assert ask.route("Does metformin need insulin too?") == "diabetes"
        assert ask.route("which inhaler for asthma") == "asthma"
        assert ask.route("what causes a migraine") is None
        assert ask.route("diabetic foot") is None  # whole words only
    finally:
        ask.topics.cache_clear()


def test_results_page_shows_adapters():
    html = client.get("/").get_data(as_text=True)
    assert "Topic adapters" in html and "Heart failure" in html and "(-17%)" in html
