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
