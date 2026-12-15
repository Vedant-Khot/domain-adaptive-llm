import sys
import pytest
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


def test_new_domain_flow_corrects_spelling_and_starts_training(monkeypatch, tmp_path):
    import json, scope, llm
    train = _train_tmp(monkeypatch, tmp_path)
    monkeypatch.setattr(scope, "JOBS", tmp_path / "jobs")
    searched = []
    monkeypatch.setattr(scope, "find_data", lambda d, a, syn=(): searched.append((d, list(syn))) or _src(50_000, lic="mit"))
    monkeypatch.setattr(llm, "review_scope", lambda d, a: ({"verdict": "ok", "reason": "single disease",
                        "narrower": "type 2 diabetes self-management", "name": "type 2 diabetes", "test_word": "diabetes",
                        "synonyms": ["type 2 dibaties", "type 2 diabetes", "T2DM", "<bad>"]}, "groq"))
    monkeypatch.setattr(llm, "review_recipe", lambda *x: ({"verdict": "approve", "reasons": ["fine"], "suggestions": []}, "groq"))
    monkeypatch.setattr(scope, "search_datasets", lambda d, w: [{"site": "Kaggle", "name": "Diabetes Health Indicators",
                        "url": "https://www.kaggle.com/datasets/x/y", "license": "CC0", "popularity": "9 votes"}])
    html = client.post("/new", data={"disease": "type 2 dibaties", "audience": "patients"}).get_data(as_text=True)
    assert searched == [("type 2 diabetes", ["type 2 diabetes", "T2DM"])]  # fixed name used; typo and <bad> dropped
    assert 'spelling corrected from "type 2 dibaties"' in html and "Use this scope" in html
    assert "50,000" in html and "Start training" in html and "MedlinePlus" in html
    assert "Diabetes Health Indicators" in html and "datasetsearch.research.google.com/search?query=type+2+diabetes" in html
    api = FakeKaggle()
    monkeypatch.setattr(train, "_api", lambda: api)
    r = client.post("/new/start", data={"job": "type-2-diabetes-patients"})
    assert r.status_code == 303 and r.headers["Location"].endswith("/train/type_2_diabetes_patients")
    assert "('type_2_diabetes_patients', 'type 2 diabetes', 'diabetes', 'patients')" in api.pushed[0]["run.py"]
    assert json.loads((tmp_path / "jobs" / "type-2-diabetes-patients.json").read_text())["status"] == "training"
    assert "type 2 diabetes" in client.get("/train").get_data(as_text=True)  # listed under your own topics
    assert "Training: type 2 diabetes patients" in client.get("/train/type_2_diabetes_patients").get_data(as_text=True)


def test_new_domain_blocks_training_when_reviewer_says_unsafe(monkeypatch, tmp_path):
    import scope, llm
    monkeypatch.setattr(scope, "search_datasets", lambda d, w: [])  # no network in tests
    monkeypatch.setattr(scope, "JOBS", tmp_path)
    monkeypatch.setattr(scope, "find_data", lambda d, a, syn=(): _src(50_000, lic="mit"))
    monkeypatch.setattr(llm, "review_scope", lambda d, a: ({"verdict": "unsafe", "reason": "dosing"}, "groq"))
    html = client.post("/new", data={"disease": "insulin dosing", "audience": "patients"}).get_data(as_text=True)
    assert "Start training" not in html and "judged it unsafe" in html
    assert client.post("/new/start", data={"job": "insulin-dosing-patients"}).status_code == 400


def test_new_domain_rejects_bad_input():
    html = client.post("/new", data={"disease": "<script>", "audience": "patients"}).get_data(as_text=True)
    assert "Use 2-80 letters" in html and "<script>" not in html.split("</form>")[0].split("value=")[1][:20]
    assert client.post("/new/start", data={"job": "../results"}).status_code == 404
    import app as app_mod
    assert app_mod.DISEASE_RE.fullmatch("mergers & acquisitions / M&A")
    assert app_mod.DISEASE_RE.fullmatch("U.S. 401(k) & taxes")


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
    monkeypatch.setattr(scope, "search_datasets", lambda d, w: [])  # no network in tests
    monkeypatch.setattr(scope, "JOBS", tmp_path)
    monkeypatch.setattr(scope, "find_data", lambda d, a, syn=(): _src(50_000, lic="mit"))
    def down(*a):
        raise RuntimeError("all reviewers failed")
    monkeypatch.setattr(llm, "review_scope", down)
    html = client.post("/new", data={"disease": "asthma", "audience": "patients"}).get_data(as_text=True)
    assert "Reviewer unavailable" in html and "Start training" in html and 'containing "asthma"' in html


def test_route_picks_adapter_by_keyword(tmp_path, monkeypatch):
    import ask, json
    for name, kws in [("diabetes", ["diabetes", "metformin", "insulin"]), ("asthma", ["asthma", "inhaler"])]:
        (tmp_path / name).mkdir()
        (tmp_path / name / "topic.json").write_text(json.dumps({"keywords": kws}))
    monkeypatch.setattr(ask, "ADAPTERS", tmp_path)
    ask.clear_caches()
    try:
        assert ask.route("Does metformin need insulin too?", semantic=False) == "diabetes"
        assert ask.route("which inhaler for asthma", semantic=False) == "asthma"
        assert ask.route("what causes a migraine", semantic=False) is None
        assert ask.route("diabetic foot", semantic=False) is None  # whole words only in keyword mode
    finally:
        ask.clear_caches()


def test_semantic_routing_and_base_model_filter(tmp_path, monkeypatch):
    import json, torch
    import ask

    (tmp_path / "diabetes").mkdir()
    (tmp_path / "diabetes" / "topic.json").write_text(json.dumps({
        "base_model": ask.MODEL_ID, "keywords": ["diabetes", "insulin"], "description": "diabetes: diabetes, insulin"
    }))
    (tmp_path / "old_asthma").mkdir()
    (tmp_path / "old_asthma" / "topic.json").write_text(json.dumps({"keywords": ["asthma"]}))
    (tmp_path / "old_asthma" / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "Qwen/Qwen3-0.6B"}))

    def fake_embed(texts):
        out = []
        for t in texts:
            tl = t.lower()
            if "diabet" in tl or "blood sugar" in tl:
                out.append([1.0, 0.0, 0.0])
            elif "migraine" in tl:
                out.append([0.0, 0.0, 1.0])
            else:
                out.append([0.0, 1.0, 0.0])
        return torch.tensor(out, dtype=torch.float32)

    monkeypatch.setattr(ask, "ADAPTERS", tmp_path)
    monkeypatch.setattr(ask, "_embedder", lambda: fake_embed)
    ask.clear_caches()
    try:
        assert list(ask.topics()) == ["diabetes"]  # 0.6B adapter filtered out
        assert ask.route("diabetic foot ulcer") == "diabetes"  # rescued semantically
        assert ask.route("what causes a migraine") is None     # below similarity threshold
    finally:
        ask.clear_caches()


def test_results_page_shows_adapters():
    html = client.get("/").get_data(as_text=True)
    assert "Topic adapters" in html and "Heart failure" in html and "(-17%)" in html


class FakeKaggle:
    def __init__(self, status="RUNNING", log="", out=None):
        self.status, self.log, self.out, self.pushed = status, log, out, []
    def dataset_create_new(self, folder, **k):
        from pathlib import Path
        self.datasets = getattr(self, "datasets", []) + [Path(folder, "upload.txt").read_text()]
    def dataset_status(self, ref):
        return "ready"
    def kernels_push(self, folder):
        from pathlib import Path
        self.pushed.append({f.name: f.read_text() for f in Path(folder).iterdir()})
    def kernels_status(self, k):
        return type("S", (), {"status": f"KernelWorkerStatus.{self.status}", "failure_message": None})()
    def kernels_logs(self, k):
        return self.log
    def kernels_output(self, k, path):
        import shutil
        shutil.copytree(self.out, path, dirs_exist_ok=True)


def _train_tmp(monkeypatch, tmp_path):
    import train
    monkeypatch.setattr(train, "VOLUME", tmp_path)
    monkeypatch.setattr(train, "JOBS", tmp_path / "train_jobs")
    return train


def test_train_start_pushes_one_topic_and_blocks_a_second(tmp_path, monkeypatch):
    train = _train_tmp(monkeypatch, tmp_path)
    api = FakeKaggle()
    train.start("asthma", api)
    code = api.pushed[0]["run.py"]
    assert "TOPICS = [('asthma', 'asthma', 'asthma', 'patients')]" in code and code.count("TOPICS = [") == 1 and "lora-asthma" in api.pushed[0]["kernel-metadata.json"]
    assert train.busy() == "asthma"
    with pytest.raises(RuntimeError):
        train.start("stroke", api)
    with pytest.raises(ValueError):
        train.start("../etc", api)


def test_train_progress_from_log():
    import train
    assert train.progress("", "KernelWorkerStatus.QUEUED")[0] == 0
    assert train.progress("fetched 200 abstracts\nfetched 400 abstracts", "RUNNING") == (1, "400 of 20000")
    assert train.progress("train docs: 5 test questions: 3", "RUNNING")[0] == 2
    assert train.progress("BASE {}\ntrainable params: 1\n 12/860 [00:10]\n 40/860 [00:30]", "RUNNING") == (3, "step 40 of 860")
    assert train.progress("trainable params: 1\nADAPTED {}", "RUNNING")[0] == 5


def test_train_finish_installs_kept_adapter(tmp_path, monkeypatch):
    import json
    train = _train_tmp(monkeypatch, tmp_path)
    out = tmp_path / "kaggle_out" / "llm_adapters" / "asthma"
    (out / "adapter").mkdir(parents=True)
    for f in ("adapter_config.json", "adapter_model.safetensors", "topic.json"):
        (out / "adapter" / f).write_text("x")
    (out / "metrics.json").write_text(json.dumps({"test_questions": 16, "keep": True,
        "base": {"answer_ppl": 10.0, "general_ppl": 44.0}, "adapted": {"answer_ppl": 8.0, "general_ppl": 40.0}}))
    train.start("asthma", FakeKaggle())
    job = train.refresh("asthma", FakeKaggle("COMPLETE", out=tmp_path / "kaggle_out"))
    assert job["state"] == "kept" and (tmp_path / "adapters" / "asthma" / "topic.json").exists()
    assert train.busy() is None
    assert train.refresh("stroke", FakeKaggle()) is None


def test_train_pages(tmp_path, monkeypatch):
    train = _train_tmp(monkeypatch, tmp_path)
    monkeypatch.setattr(train, "_api", lambda: FakeKaggle(log="fetched 800 abstracts"))
    assert "Plan and start training" in client.get("/train").get_data(as_text=True)
    r = client.post("/train", data={"topic": "stroke"})
    assert r.status_code == 303 and r.headers["Location"].endswith("/train/stroke")
    html = client.get("/train/stroke").get_data(as_text=True)
    assert "800 of 20000" in html and 'http-equiv="refresh"' in html
    assert client.post("/train", data={"topic": "nope"}).status_code == 400
    assert client.get("/train/nope").status_code == 404


def test_search_datasets_filters_off_topic_and_survives_failures(monkeypatch):
    import scope, train, types, huggingface_hub
    hf = [types.SimpleNamespace(id="a/pima-diabetes", downloads=900, tags=["license:mit"]),
          types.SimpleNamespace(id="b/covid-19", downloads=5000, tags=[])]
    monkeypatch.setattr(huggingface_hub.HfApi, "list_datasets", lambda self, **k: hf)
    def no_kaggle():
        raise RuntimeError("no token")
    monkeypatch.setattr(train, "_api", no_kaggle)
    got = scope.search_datasets("type 2 diabetes", "diabetes")
    assert [g["name"] for g in got] == ["a/pima-diabetes"] and got[0]["license"] == "mit"


def test_upload_parse_and_checks():
    import uploads, pytest
    words = " ".join(["glucose"] * 2100)
    assert len(uploads.parse("a.txt", f"Doc one {words}\n\nDoc two is long enough to keep".encode())) == 2
    csv_qa = "question,answer\nWhat is it?," + words + "\n"
    assert uploads.parse("a.csv", csv_qa.encode())[0].startswith("What is it?\n")
    assert len(uploads.parse("a.jsonl", ('{"text": "' + words + '"}\n').encode())) == 1
    for name, data, msg in [("a.pdf", b"x", ".txt, .csv"), ("a.txt", b"short text here ok", "words"),
                            ("a.csv", b"title\nx\n", "need a column"), ("a.txt", b"\xff\xfe", "UTF-8")]:
        with pytest.raises(ValueError, match=msg):
            uploads.parse(name, data)
    assert uploads.pii_found(["Call 555-123-4567, DOB 1/2/1950"]) == ["phone number", "date of birth"]
    assert uploads.pii_found(["HbA1c fell 1.2% in 2019 (n=340)"]) == []


def test_new_domain_upload_flow(monkeypatch, tmp_path):
    import scope, llm, json
    train = _train_tmp(monkeypatch, tmp_path)
    monkeypatch.setattr(scope, "JOBS", tmp_path / "jobs")
    monkeypatch.setattr(scope, "find_data", lambda d, a, syn=(): _src(500, lic="mit"))  # too little PubMed data
    monkeypatch.setattr(scope, "search_datasets", lambda d, w: [])
    monkeypatch.setattr(llm, "review_scope", lambda d, a: ({"verdict": "ok", "reason": "ok", "test_word": "gout"}, "groq"))
    monkeypatch.setattr(llm, "review_recipe", lambda *x: ({"verdict": "approve"}, "groq"))
    import io
    body = ("Gout leaflet " + " ".join(["uric"] * 2100)).encode()
    form = lambda **k: {"disease": "gout", "audience": "patients", "upload_mode": "only",
                        "upload": (io.BytesIO(body), "notes.txt"), **k}
    html = client.post("/new", data=form(), content_type="multipart/form-data").get_data(as_text=True)
    assert "tick the box" in html and "Start training" not in html
    pii = form(upload=(io.BytesIO(body + b" mail me a@b.com"), "n.txt"), upload_ok="1")
    assert "personal data (email address)" in client.post("/new", data=pii, content_type="multipart/form-data").get_data(as_text=True)
    html = client.post("/new", data=form(upload_ok="1"), content_type="multipart/form-data").get_data(as_text=True)
    assert "used on its own" in html and "Start training" in html  # only-file mode ignores the small PubMed count
    assert (tmp_path / "uploads" / "gout-patients.txt").exists()
    api = FakeKaggle()
    monkeypatch.setattr(train, "_api", lambda: api)
    monkeypatch.setattr(train.time, "sleep", lambda s: None)
    assert client.post("/new/start", data={"job": "gout-patients"}).status_code == 303
    assert "('gout_patients', 'gout', 'gout', 'patients', 'only')" in api.pushed[-1]["run.py"]
    assert "upload-gout-patients" in api.pushed[-1]["kernel-metadata.json"] and api.datasets


class _FakeProc:
    def __init__(self, rc=None, pid=99999):
        self.rc, self.pid = rc, pid
    def poll(self):
        return self.rc


def test_local_train_runner_and_custom_sources(monkeypatch, tmp_path):
    import json
    train = _train_tmp(monkeypatch, tmp_path)
    launched = []
    proc = _FakeProc(rc=None)

    def fake_launch(cmd, log_path):
        launched.append((cmd, log_path))
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("HF dataset a/b: 10 docs, 10 kept\ntrain docs: 9  test questions: 1 (heldout_val)\n", encoding="utf-8")
        return proc

    with pytest.raises(ValueError, match="at least one"):
        train.start("migraine", term="migraine", test="migraine", audience="clinicians",
                    runner="local", use_pubmed=False, use_medlineplus=False, launcher=fake_launch)

    job = train.start("migraine", term="migraine", test="migraine", audience="patients",
                      runner="local", use_pubmed=False, use_medlineplus=True,
                      hf_dataset="org/migraine-qa", hf_column="text", n=2000, epochs=2, ctx=256,
                      keywords="migraine, headache", launcher=fake_launch)
    assert job["runner"] == "local" and train.busy() == "migraine"
    cmd, log_path = launched[0]
    assert "--no_pubmed" in cmd and "--hf_dataset" in cmd and "org/migraine-qa" in cmd
    assert "--epochs" in cmd and "2.0" in cmd and "--ctx" in cmd and "256" in cmd

    live = train.refresh("migraine")
    assert live["state"] == "running" and live["step"] == 2

    out = train.local_out_dir("migraine")
    (out / "adapter").mkdir(parents=True)
    for f in ("adapter_config.json", "adapter_model.safetensors", "topic.json"):
        (out / "adapter" / f).write_text("x")
    (out / "metrics.json").write_text(json.dumps({
        "test_questions": 12, "eval_mode": "heldout_val", "keep": True,
        "base": {"answer_ppl": 12.0, "general_ppl": 44.0},
        "adapted": {"answer_ppl": 9.0, "general_ppl": 42.0},
    }))
    proc.rc = 0
    done = train.refresh("migraine")
    assert done["state"] == "kept" and done["eval_mode"] == "heldout_val"
    assert (tmp_path / "adapters" / "migraine" / "topic.json").exists()
    assert train.busy() is None


def test_local_train_failure_reports_log(monkeypatch, tmp_path):
    train = _train_tmp(monkeypatch, tmp_path)
    proc = _FakeProc(rc=None)

    def fake_launch(cmd, log_path):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("AssertionError: no training documents\n", encoding="utf-8")
        return proc

    train.start("asthma", runner="local", launcher=fake_launch)
    proc.rc = 1
    job = train.refresh("asthma")
    assert job["state"] == "failed" and "no training documents" in job["error"]


def test_train_page_custom_topic_and_local_form(monkeypatch, tmp_path):
    import io
    train = _train_tmp(monkeypatch, tmp_path)
    monkeypatch.setattr(train, "has_local_gpu", lambda: True)
    monkeypatch.setattr(train, "local_gpu_name", lambda: "NVIDIA RTX 5060 Ti")
    captured = []
    monkeypatch.setattr(train, "_spawn_local", lambda cmd, lp: captured.append(cmd) or _FakeProc(rc=None))

    html = client.get("/train").get_data(as_text=True)
    assert "Custom topic" in html and "Hugging Face dataset" in html and "NVIDIA RTX 5060 Ti" in html

    # Missing source when PubMed/MedlinePlus unchecked shows clean error
    err = client.post("/train", data={"topic": "__custom__", "custom_topic": "sleep apnea", "audience": "clinicians",
                                      "sources_form": "1", "runner": "local"}).get_data(as_text=True)
    assert "select at least one training data source" in err

    # Upload + custom topic + local GPU
    body = ("Sleep apnea leaflet " + " ".join(["apnea"] * 2100)).encode()
    r = client.post("/train", data={
        "topic": "__custom__", "custom_topic": "sleep apnea", "keywords": "apnea, cpap",
        "audience": "patients", "sources_form": "1", "use_pubmed": "1", "n": "2000",
        "runner": "local", "upload_mode": "add", "upload_ok": "1",
        "upload": (io.BytesIO(body), "apnea.txt"),
    }, content_type="multipart/form-data")
    assert r.status_code == 303 and r.headers["Location"].endswith("/train/sleep_apnea")
    assert "--extra_data" in captured[0] and "--keywords" in captured[0]
    job_html = client.get("/train/sleep_apnea").get_data(as_text=True)
    assert "Start on local GPU" in job_html and "NVIDIA RTX 5060 Ti" in job_html


def test_train_lora_helpers(monkeypatch):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import train_lora

    tr, val = train_lora.split_heldout([f"doc {i}" for i in range(10)], seed=0)
    assert len(val) == 1 and len(tr) == 9
    tr1, val1 = train_lora.split_heldout([" ".join([f"w{i}" for i in range(20)])])
    assert len(tr1) == 1 and len(val1) == 1

    class FakeDS(list):
        column_names = ["question", "answer"]

    monkeypatch.setattr(train_lora, "load_dataset", lambda repo, split="train": FakeDS([
        {"question": "What is asthma?", "answer": "Asthma is a chronic lung condition affecting airways."},
        {"question": "Short?", "answer": "x"},
    ]))
    docs = train_lora.load_hf_docs("fake/repo", max_docs=5)
    assert len(docs) == 1 and docs[0].startswith("What is asthma?")


def test_chunk_doc_and_hybrid_rag(tmp_path, monkeypatch):
    import torch
    import ask

    assert ask.chunk_doc("short abstract") == ["short abstract"]
    long_text = " ".join(f"word{i}" for i in range(400))
    chunks = ask.chunk_doc(long_text, max_chars=500, overlap=80)
    assert len(chunks) >= 3 and all(len(c) <= 500 for c in chunks)

    # Dense embeddings rescue a query using synonyms not present in BM25 tokens
    docs = ["Unrelated cardiology study", "Dyspnea management in chronic lung disease", "General nutrition guide"]

    def fake_embed(texts):
        out = []
        for t in texts:
            tl = t.lower()
            if "dyspnea" in tl or "shortness of breath" in tl:
                out.append([1.0, 0.0, 0.0])
            else:
                out.append([0.0, 1.0, 0.0])
        return torch.tensor(out, dtype=torch.float32)

    idx = ask.HybridIndex(docs, embed_fn=fake_embed, cache_path=tmp_path / "c.pt")
    assert (tmp_path / "c.pt").exists()
    hits = idx.search("shortness of breath", k=1)
    assert hits == ["Dyspnea management in chronic lung disease"]

    # Missing CORPUS files don't raise FileNotFoundError; per-topic corpus takes priority
    monkeypatch.setattr(ask, "CORPUS", [tmp_path / "missing.txt"])
    monkeypatch.setattr(ask, "CORPORA_DIR", tmp_path / "corpora")
    monkeypatch.setattr(ask, "_embedder", lambda: None)
    (tmp_path / "corpora").mkdir()
    (tmp_path / "corpora" / "asthma.txt").write_text("Asthma inhaler guide<|endoftext|>General health tip", encoding="utf-8")
    ask.clear_caches()
    try:
        assert ask.index().search("anything") == []
        assert ask.search_sources("inhaler", topic="asthma", k=2) == ["Asthma inhaler guide"]
    finally:
        ask.clear_caches()


def test_sft_helpers_and_qa_upload(monkeypatch, tmp_path):
    import io, sys, uploads
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import train_lora

    csv_data = ("question,answer\n" + "What is asthma?," + " ".join(["airway"] * 2100) + "\n").encode()
    qa_pairs = uploads.parse_qa("qa.csv", csv_data)
    assert len(qa_pairs) == 1 and qa_pairs[0]["question"] == "What is asthma?"

    class FakeTok:
        pad_token_id = 0
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False):
            return "|".join(f"{m['role']}:{m['content']}" for m in msgs) + ("|asst:" if add_generation_prompt else "")
        def __call__(self, text, add_special_tokens=False):
            ids = [ord(c) % 200 + 1 for c in text]
            return type("T", (), {"input_ids": ids})()

    rows = train_lora.encode_sft_examples([{"question": "Q?", "answer": "Answer text.", "context": "Ctx"}], FakeTok())
    assert len(rows) == 1
    assert rows[0]["labels"][0] == -100 and any(x != -100 for x in rows[0]["labels"])
    batch = train_lora.sft_collator(0)(rows + [{"input_ids": [1, 2], "labels": [-100, 2]}])
    assert batch["input_ids"].shape[0] == 2 and batch["labels"][1, -1] == -100

    train = _train_tmp(monkeypatch, tmp_path)
    captured = []
    monkeypatch.setattr(train, "_spawn_local", lambda cmd, lp: captured.append(cmd) or _FakeProc(rc=None))
    r = client.post("/train", data={
        "topic": "asthma", "audience": "patients", "sources_form": "1", "use_pubmed": "1",
        "sft": "1", "runner": "local", "upload_mode": "add", "upload_ok": "1",
        "upload": (io.BytesIO(csv_data), "qa.csv"),
    }, content_type="multipart/form-data")
    assert r.status_code == 303
    assert "--sft" in captured[0] and "--sft_data" in captured[0]


def test_kaggle_missing_token_does_not_exit_server(monkeypatch):
    import sys, types, train
    fake_mod = types.ModuleType("kaggle.api.kaggle_api_extended")
    class FakeKaggleApi:
        def authenticate(self):
            raise SystemExit(1)
    fake_mod.KaggleApi = FakeKaggleApi
    monkeypatch.setitem(sys.modules, "kaggle", types.ModuleType("kaggle"))
    monkeypatch.setitem(sys.modules, "kaggle.api", types.ModuleType("kaggle.api"))
    monkeypatch.setitem(sys.modules, "kaggle.api.kaggle_api_extended", fake_mod)
    with pytest.raises(RuntimeError, match="Kaggle credentials"):
        train._api()


def test_learn_and_tracer_pages(monkeypatch):
    import ask
    html = client.get("/learn").get_data(as_text=True)
    assert "Inside LoRA" in html and "How Adapter Routing Happens" in html and "Worked Example Trace" in html and "Tokenization Inspector" in html
    monkeypatch.setattr(ask, "route_with_reason", lambda q: ("asthma", "keyword"))
    monkeypatch.setattr(ask, "search_sources", lambda q, topic=None, k=3: ["Asthma guide\nInhaled corticosteroids."])
    post_html = client.post("/learn", data={"tok_text": "pembrolizumab asthma", "sim_q": "asthma inhaler"}).get_data(as_text=True)
    assert "Routed adapter: asthma" in post_html and "Inhaled corticosteroids." in post_html
    assert client.get("/learn/tracer").status_code == 200
    tr_html = client.get("/learn/training").get_data(as_text=True)
    assert "Complete Training Flow" in tr_html and "Perplexity (PPL)" in tr_html and "Causal Mask Gradient Proof" in tr_html


def test_prepare_pubmed_clamps_to_available_count(monkeypatch, tmp_path):
    import json, sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import prepare_pubmed

    fetched_calls = []

    def fake_get(endpoint, **params):
        if endpoint == "esearch.fcgi":
            return json.dumps({"esearchresult": {"count": "5", "querykey": "1", "webenv": "w"}}).encode()
        fetched_calls.append((params["retstart"], params["retmax"]))
        return b"<PubmedArticleSet><Article><ArticleTitle>T</ArticleTitle><AbstractText>Body</AbstractText></Article></PubmedArticleSet>"

    monkeypatch.setattr(prepare_pubmed, "get", fake_get)
    monkeypatch.setattr(prepare_pubmed.time, "sleep", lambda s: None)
    monkeypatch.setattr(sys, "argv", ["prepare_pubmed.py", "--n", "800", "--out", str(tmp_path)])
    prepare_pubmed.main()
    assert fetched_calls == [(0, 5)]


def test_non_medical_finance_isolation_and_new_domain(monkeypatch, tmp_path):
    import json, sys, ask, scope, llm
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import train_lora

    # 1. Finance RAG never pulls medical CORPUS docs
    (tmp_path / "adapters" / "finance").mkdir(parents=True)
    (tmp_path / "adapters" / "finance" / "topic.json").write_text(json.dumps({
        "base_model": ask.MODEL_ID, "domain_type": "general", "keywords": ["finance", "balance sheet"]
    }))
    (tmp_path / "corpora").mkdir()
    (tmp_path / "corpora" / "finance.txt").write_text("Balance sheet shows assets and liabilities.", encoding="utf-8")
    med = tmp_path / "med.txt"
    med.write_text("Diabetes insulin paper.<|endoftext|>Asthma airway study.", encoding="utf-8")
    monkeypatch.setattr(ask, "ADAPTERS", tmp_path / "adapters")
    monkeypatch.setattr(ask, "CORPORA_DIR", tmp_path / "corpora")
    monkeypatch.setattr(ask, "CORPUS", [med])
    monkeypatch.setattr(ask, "_embedder", lambda: None)
    ask.clear_caches()
    try:
        hits = ask.search_sources("balance sheet", topic="finance", k=3)
        assert hits == ["Balance sheet shows assets and liabilities."]
        assert ask.topic_domain("finance") == "general"
    finally:
        ask.clear_caches()

    # 2. HF instruction+output extraction & skipping PubMedQA for general domains
    class FakeFin(list):
        column_names = ["instruction", "input", "output"]
    monkeypatch.setattr(train_lora, "load_dataset", lambda repo, split="train": FakeFin([
        {"instruction": "What is EBITDA?", "input": "", "output": "Earnings before interest, taxes, depreciation, and amortization."}
    ]))
    qa = train_lora.load_hf_qa("gbharti/finance-alpaca", max_examples=5)
    assert len(qa) == 1 and qa[0]["question"] == "What is EBITDA?"
    sft = train_lora.build_sft_pairs("finance", "finance", set(), hf_qa_pairs=qa, domain_type="general")
    assert len(sft) == 1

    # 3. /new with domain_type=general skips PubMed, shows Select dataset button, and launches with --domain_type general
    train = _train_tmp(monkeypatch, tmp_path)
    monkeypatch.setattr(scope, "JOBS", tmp_path / "jobs")
    monkeypatch.setattr(scope, "search_datasets", lambda d, w: [
        {"site": "Hugging Face", "name": "gbharti/finance-alpaca", "url": "https://huggingface.co/datasets/gbharti/finance-alpaca", "license": "mit", "popularity": "10,000 downloads"}
    ])
    monkeypatch.setattr(llm, "review_scope", lambda d, a, domain_type="medical": ({"verdict": "ok", "reason": "focused", "test_word": "finance"}, "groq"))
    monkeypatch.setattr(llm, "review_recipe", lambda *x: ({"verdict": "approve"}, "groq"))
    html = client.post("/new", data={"disease": "personal finance", "domain_type": "general", "audience": "patients"}).get_data(as_text=True)
    assert "Start training" in html and "gbharti/finance-alpaca" in html and "Select dataset" in html
    captured = []
    monkeypatch.setattr(train, "_spawn_local", lambda cmd, lp: captured.append(cmd) or _FakeProc(rc=None))
    r = client.post("/new/start", data={"job": "personal-finance-patients", "sources_form": "1",
                                        "runner": "local", "hf_dataset": "gbharti/finance-alpaca", "sft": "1"})
    assert r.status_code == 303
    assert "--domain_type" in captured[0] and "general" in captured[0] and "--no_pubmed" in captured[0]
