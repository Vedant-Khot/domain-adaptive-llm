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
    monkeypatch.setattr(ask, "answer", lambda q, s: "fake answer")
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


def test_strip_source_notes():
    import ask
    raw = "[1] Some title. No relevant information.\n[2] Other. No relevant information.\n\nThroat burning suggests reflux [3]."
    assert ask.strip_source_notes(raw) == "Throat burning suggests reflux [3]."
