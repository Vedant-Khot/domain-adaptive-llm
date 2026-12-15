"""Deploy the web interface (Results, Ask, Docs) to Modal.

One-time:  modal token new
           modal volume create medical-v5-assets
           modal volume put medical-v5-assets kaggle_out_v5/checkpoints /checkpoints
           modal volume put medical-v5-assets kaggle_out_v5/data /data
           modal volume put medical-v5-assets <adapter dir> /adapters/<topic>   (D20: one LoRA per topic)
           modal secret create app-password APP_PASSWORD=<choose one>
           llm-keys secret: GROQ_API_KEY, MISTRAL_API_KEY, KAGGLE_API_KEY (Train page), optional KAGGLE_USERNAME
Deploy:    modal deploy modal_app.py
"""
import modal

APP_DIR = "/root/app"
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("flask", "markdown", "tiktoken", "transformers>=4.51", "huggingface_hub", "peft", "kaggle>=2.2", "six")  # kaggle: Train page starts runs
    .run_commands("python -c \"from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-1.7B')\"")  # bake weights into the image
    .add_local_dir("llm_core", f"{APP_DIR}/llm_core")
    .add_local_dir("web", f"{APP_DIR}/web")
    .add_local_dir("docs", f"{APP_DIR}/docs")
    .add_local_file("results.json", f"{APP_DIR}/results.json")
    .add_local_file("prepare_pubmed.py", f"{APP_DIR}/prepare_pubmed.py")  # PubMed check on the New domain page
    .add_local_file("llm_tracer.html", f"{APP_DIR}/llm_tracer.html")  # /learn/tracer interactive math visualizer
    .add_local_file("kaggle_adapters/run.py", f"{APP_DIR}/kaggle_adapters/run.py")  # Train page: Kaggle runner template
)
app = modal.App("domain-adaptive-llm", image=image)
assets = modal.Volume.from_name("medical-v5-assets")  # abstracts for search, topic adapters, Train jobs


@app.function(volumes={f"{APP_DIR}/kaggle_out_v5": assets}, secrets=[modal.Secret.from_name("app-password"), modal.Secret.from_name("llm-keys")],
              memory=6144, scaledown_window=300)  # sleeps after 5 idle minutes, so it costs nothing when unused
@modal.wsgi_app()
def web():
    import sys
    sys.path.insert(0, f"{APP_DIR}/web")
    from app import app as flask_app
    return flask_app
