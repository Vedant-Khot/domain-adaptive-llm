"""Train page backend: start a topic-adapter run on Kaggle, read its live log for progress, install the result.

State lives in JOBS (one JSON per topic) next to the adapters, so on Modal both sit on the volume.
"""
import json, os, re, shutil, tempfile, time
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


def _api():
    if os.environ.get("KAGGLE_API_KEY") and not os.environ.get("KAGGLE_API_TOKEN"):
        os.environ["KAGGLE_API_TOKEN"] = os.environ["KAGGLE_API_KEY"]  # the name stored in the llm-keys secret
    from kaggle.api.kaggle_api_extended import KaggleApi  # lazy: importing `kaggle` itself authenticates
    api = KaggleApi()
    api.authenticate()
    return api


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
    """Catalog topics (None = never started), then custom topics started from the New domain page."""
    jobs = {slug: load(slug) for slug in TOPICS}
    for f in sorted(JOBS.glob("*.json")):
        jobs.setdefault(f.stem, load(f.stem))
    return jobs


def busy():
    """Topic of the run in progress, if any: one Kaggle run at a time."""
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


def start(slug, api=None, term=None, test=None, audience="patients", upload=None, upload_mode="add"):
    """Catalog topic by slug, or a custom topic with its PubMed term and MedQuAD test word (checked by the caller).
    upload: path of a checked upload (web/uploads.py), sent to Kaggle with the run."""
    if slug in TOPICS:
        term, test, _ = TOPICS[slug]
    elif not (SLUG_RE.fullmatch(slug) and term and test):
        raise ValueError("unknown topic")
    if audience not in ("patients", "clinicians"):
        raise ValueError("bad audience")
    if upload_mode not in ("add", "only"):
        raise ValueError("bad upload mode")
    if busy():
        raise RuntimeError(f"{busy()} is still training; one run at a time")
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
    job = {"topic": slug, "kernel": meta["id"], "state": "running", "started": time.strftime("%Y-%m-%d %H:%M"),
           "term": term, "test_word": test, "audience": audience, "upload_mode": upload_mode if upload else None}
    save(job)
    return job


def progress(log, kaggle_status):
    """(index of the current step, detail text) from the Kaggle status and the live log."""
    if "QUEUED" in kaggle_status or not log:
        return 0, "waiting for a free GPU"
    if "ADAPTED" in log:
        return 5, "comparing scores"
    if "trainable params" in log:
        bars = re.findall(r"(\d+)/(\d+) \[", log.split("trainable params")[-1])
        return 3, f"step {bars[-1][0]} of {bars[-1][1]}" if bars else "starting"
    if "train docs:" in log:
        return 2, "perplexity on the MedQuAD answers and general English"
    fetched = re.findall(r"fetched (\d+) abstracts", log)
    return 1, f"{fetched[-1]} of 20000" if fetched else "starting"


def refresh(slug, api=None):
    """Poll Kaggle for a running job; when it ends, install a kept adapter. Returns the job with live fields."""
    job = load(slug)
    if not job or job["state"] != "running":
        return job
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
        m = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
        job["metrics"] = {k: {x: m[k][x] for x in ("answer_ppl", "general_ppl")} for k in ("base", "adapted")}
        job["test_questions"], job["keep"] = m["test_questions"], m["keep"]
        if m["keep"]:
            dest = VOLUME / "adapters" / slug
            shutil.rmtree(dest, ignore_errors=True)
            dest.mkdir(parents=True)
            for f in ("adapter_config.json", "adapter_model.safetensors", "topic.json"):
                shutil.copy(out / "adapter" / f, dest / f)
    job["state"] = "kept" if job["keep"] else "discarded"
    save(job)
    import ask  # new adapter: reload the model with it on the next question
    ask.topics.cache_clear()
    ask.model.cache_clear()
    return job
