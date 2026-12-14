# Kaggle runner for topic adapters. web/train.py rewrites the TOPICS line to train one topic from the Train page.
import json, os, subprocess, sys
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # Kaggle gives 2x T4; DataParallel gathers 151k-vocab logits on GPU 0 -> OOM
import torch
assert torch.cuda.is_available(), "No GPU: set Accelerator to GPU"
subprocess.run(["git", "clone", "-q", "https://github.com/Vedant-Khot/domain-adaptive-llm.git", "/kaggle/working/repo"], check=True)
os.chdir("/kaggle/working/repo")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "peft", "transformers>=4.51", "datasets"], check=True)
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)  # breaks new peft
OUT = "/kaggle/working/llm_adapters"
TOPICS = [("diabetes", "type 2 diabetes", "diabetes", "patients"), ("asthma", "asthma", "asthma", "patients"),
          ("depression", "depression", "depression", "patients")]
for name, disease, term, audience, *upload in TOPICS:  # optional 5th field: upload mode ("add" | "only")
    print("=== training", name, flush=True)
    extra = []
    if upload:  # attached by web/train.py as a private Kaggle dataset
        import glob
        extra = ["--extra_data", glob.glob("/kaggle/input/**/upload.txt", recursive=True)[0], "--extra_mode", upload[0]]
    r = subprocess.run([sys.executable, "train_lora.py", "--disease", disease, "--test_term", term, "--audience", audience,
                        *extra, "--out", f"{OUT}/{name}"])
    print("FAILED" if r.returncode else "done", name, flush=True)
subprocess.run(["rm", "-rf", "/kaggle/working/repo"])  # keep only the adapters in the output
for name, *_ in TOPICS:
    f = f"{OUT}/{name}/metrics.json"
    if os.path.exists(f):
        m = json.load(open(f))
        print(name, "keep" if m["keep"] else "discard", m["base"]["answer_ppl"], "->", m["adapted"]["answer_ppl"],
              "| general", m["base"]["general_ppl"], "->", m["adapted"]["general_ppl"])
