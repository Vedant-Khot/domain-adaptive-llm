"""Train page backend: start a topic-adapter run on local GPU or Kaggle, track progress, install kept adapters.

State lives in JOBS (one JSON per topic) next to the adapters, so on Modal both sit on the volume.
"""
import json, os, re, shutil, subprocess, sys, tempfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VOLUME = ROOT / "kaggle_out_v5"
JOBS = VOLUME / "train_jobs"
RUNNER = ROOT / "kaggle_adapters/run.py"

# (slug, PubMed term, MedQuAD test word, test questions found on 2026-12-14). Only topics with >= 16 test questions.
CATALOG = [
    ("diabetes", "type 2 diabetes", "diabetes", 236),
    ("hypertension", "hypertension", "blood pressure", 37),
    ("heart_failure", "heart failure", "heart failure", 28),
    ("asthma", "asthma", "asthma", 16),
    ("depression", "depression", "depression", 18),
    ("stroke", "stroke", "stroke", 68),
    ("alzheimers", "alzheimer's disease", "alzheimer", 51),
    ("parkinsons", "parkinson's disease", "parkinson", 67),
    ("kidney_disease", "chronic kidney disease", "kidney disease", 157),
    ("epilepsy", "epilepsy", "epilepsy", 97),
    ("anemia", "anemia", "anemia", 145),
    ("osteoporosis", "osteoporosis", "osteoporosis", 36),
]
TOPICS = {slug: (term, test, n) for slug, term, test, n in CATALOG}
STEPS = ["Queued on Kaggle", "Download PubMed abstracts", "Score the base model", "Train the LoRA adapter",
         "Score the adapter", "Keep or discard", "Live on Ask"]
STEPS_LOCAL = ["Start on local GPU", "Prepare training data", "Score the base model", "Train the LoRA adapter",
               "Score the adapter", "Keep or discard", "Live on Ask"]
_PROCS = {}


def has_local_gpu():
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def local_gpu_name():
    try:
        import torch
        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
    except Exception:
        return ""


def steps_for(job):
    return STEPS_LOCAL if (job or {}).get("runner") == "local" else STEPS


def local_out_dir(slug):
    return VOLUME / "local_runs" / slug


def local_log_path(slug):
    return JOBS / f"{slug}.log"


def _api():
    if os.environ.get("KAGGLE_API_KEY") and not os.environ.get("KAGGLE_API_TOKEN"):
        os.environ["KAGGLE_API_TOKEN"] = os.environ["KAGGLE_API_KEY"]  # the name stored in the llm-keys secret
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi  # lazy: importing `kaggle` itself authenticates
        api = KaggleApi()
        api.authenticate()
        return api
    except SystemExit as e:
        raise RuntimeError("Kaggle credentials not configured (set KAGGLE_API_TOKEN or ~/.kaggle/access_token)") from e


def kernel_id(slug):
    return f"{os.environ.get('KAGGLE_USERNAME', 'vedantkhot')}/lora-{slug.replace('_', '-')}"


def load(slug):
    f = JOBS / f"{slug}.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def save(job):
    JOBS.mkdir(parents=True, exist_ok=True)
    (JOBS / f"{job['topic']}.json").write_text(json.dumps(job, indent=1), encoding="utf-8")
    _commit()


def _commit():
    try:  # on Modal, volume writes only persist after commit; locally there is no volume
        import modal
        modal.Volume.from_name("medical-v5-assets").commit()
    except Exception:
        pass


SLUG_RE = re.compile(r"[a-z0-9_]{1,40}")


def all_jobs():
    """Catalog topics (None = never started), then custom topics started from /train or /new."""
    jobs = {slug: load(slug) for slug in TOPICS}
    for f in sorted(JOBS.glob("*.json")):
        jobs.setdefault(f.stem, load(f.stem))
    return jobs


def busy():
    """Topic of the run in progress, if any: one run at a time."""
    return next((s for s, j in all_jobs().items() if j and j["state"] == "running"), None)


def _push_upload(api, slug, upload):
    """Send the uploaded text to Kaggle as a private dataset the run can read; wait until Kaggle has processed it."""
    ref = f"{os.environ.get('KAGGLE_USERNAME', 'vedantkhot')}/upload-{slug.replace('_', '-')}"
    with tempfile.TemporaryDirectory() as d:
        shutil.copy(upload, Path(d, "upload.txt"))
        Path(d, "dataset-metadata.json").write_text(json.dumps({"title": f"upload-{slug.replace('_', '-')}"[:50], "id": ref,
                                                               "licenses": [{"name": "other"}]}), encoding="utf-8")
        try:
            res = api.dataset_create_new(d, public=False, quiet=True)
            failed = getattr(res, "error", None)  # kaggle reports some failures in the response, not as exceptions
        except Exception as e:
            failed = str(e)
        if failed:  # usually: exists from an earlier run of this topic, so add a version
            res = api.dataset_create_version(d, "new upload", quiet=True, delete_old_versions=True)
            if getattr(res, "error", None):
                raise RuntimeError(f"Kaggle refused the upload: {res.error}")
    for _ in range(30):  # a run started before the dataset is ready would not see the file
        if "ready" in str(api.dataset_status(ref)).lower():
            return ref
        time.sleep(4)
    raise RuntimeError("Kaggle is still processing the uploaded file; try Start training again in a minute")


def _spawn_local(cmd, log_path):
    """Launch train_lora.py locally with stdout/stderr streamed to log_path."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "USE_HUB_KERNELS": "NO"}
    logf = open(log_path, "w", encoding="utf-8")
    try:
        return subprocess.Popen(cmd, cwd=str(ROOT), stdout=logf, stderr=subprocess.STDOUT, env=env)
    finally:
        logf.close()


def _pid_alive(pid):
    if not pid:
        return False
    if os.name == "nt":
        r = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True)
        return str(pid) in r.stdout
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def start(slug, api=None, term=None, test=None, audience="patients", upload=None, upload_mode="add",
          runner=None, use_pubmed=True, use_medlineplus=True, hf_dataset="", hf_column="",
          n=20000, epochs=1, lr=2e-4, ctx=512, keywords="", sft=False, sft_data=None,
          domain_type="auto", launcher=None):
    """Start a topic-adapter run on local GPU or Kaggle."""
    if slug in TOPICS:
        term, test, _ = TOPICS[slug]
    elif not (SLUG_RE.fullmatch(slug) and term and test):
        raise ValueError("unknown topic")
    if audience not in ("patients", "clinicians"):
        raise ValueError("bad audience")
    if upload_mode not in ("add", "only"):
        raise ValueError("bad upload mode")
    runner = runner or "kaggle"
    if runner not in ("local", "kaggle"):
        raise ValueError("bad runner")
    if busy():
        raise RuntimeError(f"{busy()} is still training; one run at a time")

    hf_dataset = (hf_dataset or "").strip()
    hf_column = (hf_column or "").strip()
    keywords = (keywords or "").strip()
    n = max(100, min(50000, int(n)))
    epochs = max(0.5, min(10.0, float(epochs)))
    lr = float(lr)
    ctx = max(128, min(1024, int(ctx)))

    if runner == "local":
        only_upload = bool(upload) and upload_mode == "only"
        has_sources = bool(upload) or (not only_upload and (use_pubmed or (audience == "patients" and use_medlineplus) or hf_dataset))
        if not has_sources:
            raise ValueError("select at least one training data source")
        out_dir = local_out_dir(slug)
        shutil.rmtree(out_dir, ignore_errors=True)
        cmd = [sys.executable, "-u", str(ROOT / "train_lora.py"),
               "--disease", term, "--test_term", test, "--audience", audience,
               "--n", str(n), "--lr", str(lr), "--epochs", str(epochs), "--ctx", str(ctx),
               "--out", str(out_dir)]
        if not use_pubmed:
            cmd.append("--no_pubmed")
        if not use_medlineplus:
            cmd.append("--no_medlineplus")
        if hf_dataset:
            cmd += ["--hf_dataset", hf_dataset]
            if hf_column:
                cmd += ["--hf_column", hf_column]
        if upload:
            cmd += ["--extra_data", str(upload), "--extra_mode", upload_mode]
        if sft:
            cmd.append("--sft")
            if sft_data:
                cmd += ["--sft_data", str(sft_data)]
        if domain_type in ("medical", "general"):
            cmd += ["--domain_type", domain_type]
        if keywords:
            cmd += ["--keywords", keywords]
        proc = (launcher or _spawn_local)(cmd, local_log_path(slug))
        _PROCS[slug] = proc
        job = {
            "topic": slug, "runner": "local", "base_model": "Qwen/Qwen3-1.7B", "domain_type": domain_type,
            "kernel": local_gpu_name() or "local GPU",
            "pid": getattr(proc, "pid", None), "state": "running", "started": time.strftime("%Y-%m-%d %H:%M"),
            "term": term, "test_word": test, "audience": audience,
            "upload_mode": upload_mode if upload else None,
            "n": n, "epochs": epochs, "ctx": ctx, "sft": bool(sft),
            "use_pubmed": bool(use_pubmed and not only_upload),
            "use_medlineplus": bool(use_medlineplus and audience == "patients" and not only_upload),
            "hf_dataset": hf_dataset if not only_upload else None,
        }
        save(job)
        return job

    if hf_dataset or not use_pubmed or (audience == "patients" and not use_medlineplus):
        raise ValueError("custom data sources (HF dataset or toggling PubMed/MedlinePlus) require Local GPU")

    entry = (slug, term, test, audience, upload_mode) if upload else (slug, term, test, audience)
    # the runner's TOPICS literal may span lines: replace through the closing bracket
    code = re.sub(r"^TOPICS = \[.*?\]$", f"TOPICS = [{entry!r}]", RUNNER.read_text(encoding="utf-8"),
                  count=1, flags=re.M | re.S)
    assert repr(entry) in code and code.count("TOPICS = [") == 1, "runner TOPICS line not found"
    meta = {"id": kernel_id(slug), "title": f"lora-{slug.replace('_', '-')}", "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "dataset_sources": [], "competition_sources": [], "kernel_sources": []}
    api = api or _api()
    if upload:
        meta["dataset_sources"] = [_push_upload(api, slug, upload)]
    with tempfile.TemporaryDirectory() as d:
        Path(d, "run.py").write_text(code, encoding="utf-8")
        Path(d, "kernel-metadata.json").write_text(json.dumps(meta), encoding="utf-8")
        api.kernels_push(d)
    job = {"topic": slug, "runner": "kaggle", "kernel": meta["id"], "state": "running", "started": time.strftime("%Y-%m-%d %H:%M"),
           "term": term, "test_word": test, "audience": audience, "upload_mode": upload_mode if upload else None}
    save(job)
    return job


def progress(log, kaggle_status, target_n=20000):
    """(index of the current step, detail text) from status and the live log."""
    if "QUEUED" in kaggle_status:
        return 0, "waiting for a free GPU"
    if not log:
        return (0, "starting on local GPU") if kaggle_status == "LOCAL" else (0, "waiting for a free GPU")
    if "ADAPTED" in log:
        return 5, "comparing scores"
    if "Stage 2 SFT:" in log:
        bars = re.findall(r"(\d+)/(\d+) \[", log.split("Stage 2 SFT:")[-1])
        return 3, f"Stage 2 Q&A SFT step {bars[-1][0]} of {bars[-1][1]}" if bars else "Stage 2 Q&A SFT"
    if "trainable params" in log:
        bars = re.findall(r"(\d+)/(\d+) \[", log.split("trainable params")[-1])
        return 3, f"step {bars[-1][0]} of {bars[-1][1]}" if bars else "starting"
    if "train docs:" in log:
        return 2, "scoring base model perplexity"
    fetched = re.findall(r"fetched (\d+) abstracts", log)
    if fetched:
        return 1, f"{fetched[-1]} of {target_n}"
    if any(k in log for k in ("HF dataset", "uploaded docs:", "MedlinePlus")):
        return 1, "preparing selected data"
    return 1, "starting"


def _install_result(job, out_dir):
    """Read metrics.json from out_dir, copy kept adapter into VOLUME/adapters/<slug>, and update job state."""
    slug = job["topic"]
    m = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    job["metrics"] = {k: {x: m[k][x] for x in ("answer_ppl", "general_ppl")} for k in ("base", "adapted")}
    job["test_questions"], job["keep"] = m["test_questions"], m["keep"]
    job["eval_mode"] = m.get("eval_mode", "medquad")
    job["base_model"] = m.get("model", job.get("base_model", "Qwen/Qwen3-1.7B"))
    job["sft_examples"] = m.get("sft_examples", 0)
    if m["keep"]:
        dest = VOLUME / "adapters" / slug
        shutil.rmtree(dest, ignore_errors=True)
        dest.mkdir(parents=True)
        for f in ("adapter_config.json", "adapter_model.safetensors", "topic.json"):
            shutil.copy(out_dir / "adapter" / f, dest / f)
        corpus_src = out_dir / "corpus.txt"
        if corpus_src.is_file():
            corpora_dir = VOLUME / "corpora"
            corpora_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy(corpus_src, corpora_dir / f"{slug}.txt")
    job["state"] = "kept" if job["keep"] else "discarded"
    save(job)
    import ask  # new adapter/corpus: reload on the next question
    ask.topics.cache_clear()
    ask.model.cache_clear()
    ask.clear_caches()
    return job


def _refresh_local(job):
    slug = job["topic"]
    log_path = local_log_path(slug)
    log = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    proc = _PROCS.get(slug)
    rc = proc.poll() if proc is not None else (None if _pid_alive(job.get("pid")) else 0)
    if rc is None:
        step, job["detail"] = progress(log, "LOCAL", target_n=job.get("n", 20000))
        if step != job.get("step"):
            job["step"] = step
            save({k: v for k, v in job.items() if k != "detail"})
        job["log_tail"] = "\n".join(log.splitlines()[-20:])
        return job

    _PROCS.pop(slug, None)
    out_dir = local_out_dir(slug)
    if rc != 0 or not (out_dir / "metrics.json").exists():
        tail = " | ".join(l.strip() for l in log.splitlines()[-5:] if l.strip())
        job.update(state="failed", error=f"Local training failed (exit {rc})" + (f": {tail}" if tail else ""))
        save(job)
        return job
    return _install_result(job, out_dir)


def refresh(slug, api=None):
    """Poll local process or Kaggle for a running job; when it ends, install a kept adapter."""
    job = load(slug)
    if not job:
        return None
    if job["state"] != "running":
        if job.get("runner") == "local" and local_log_path(slug).exists():
            log = local_log_path(slug).read_text(encoding="utf-8", errors="replace")
            job["log_tail"] = "\n".join(log.splitlines()[-20:])
        return job
    if job.get("runner") == "local":
        return _refresh_local(job)

    api = api or _api()
    r = api.kernels_status(job["kernel"])
    status = str(r.status)  # e.g. KernelWorkerStatus.RUNNING
    if "COMPLETE" in status:
        return finish(job, api)
    if "ERROR" in status or "CANCEL" in status:
        job.update(state="failed", error=f"Kaggle run ended: {status.split('.')[-1]} {getattr(r, 'failure_message', '') or ''}".strip())
        save(job)
        return job
    try:
        log = api.kernels_logs(job["kernel"]) or ""
    except Exception:
        log = ""
    step, job["detail"] = progress(log, status)
    if step != job.get("step"):  # remember it, so a failure page shows where it stopped
        job["step"] = step
        save({k: v for k, v in job.items() if k != "detail"})
    return job


def finish(job, api):
    slug = job["topic"]
    with tempfile.TemporaryDirectory() as d:
        api.kernels_output(job["kernel"], d)
        out = Path(d, "llm_adapters", slug)
        if not (out / "metrics.json").exists():
            job.update(state="failed", error="the run finished without results (training failed); see the log on Kaggle")
            save(job)
            return job
        return _install_result(job, out)
