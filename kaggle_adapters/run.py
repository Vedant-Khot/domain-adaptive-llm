# Kaggle runner for the D21 adapter library: same topics as colab_adapters.ipynb
import json, os, subprocess, sys
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # Kaggle gives 2x T4; DataParallel gathers 151k-vocab logits on GPU 0 -> OOM
import torch
assert torch.cuda.is_available(), "No GPU: set Accelerator to GPU"
subprocess.run(["git", "clone", "-q", "https://github.com/Vedant-Khot/domain-adaptive-llm.git", "/kaggle/working/repo"], check=True)
os.chdir("/kaggle/working/repo")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "peft", "transformers>=4.51", "datasets"], check=True)
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)  # breaks new peft
OUT = "/kaggle/working/llm_adapters"
TOPICS = [("diabetes", "type 2 diabetes", "diabetes"), ("hypertension", "hypertension", "blood pressure"),
          ("asthma", "asthma", "asthma"), ("depression", "depression", "depression"),
          ("heart_failure", "heart failure", "heart failure")]
for name, disease, term in reversed(TOPICS):  # Colab goes forward, so the two meet in the middle
    print("=== training", name, flush=True)
    r = subprocess.run([sys.executable, "train_lora.py", "--disease", disease, "--test_term", term, "--out", f"{OUT}/{name}"])
    print("FAILED" if r.returncode else "done", name, flush=True)
subprocess.run(["rm", "-rf", "/kaggle/working/repo"])  # keep only the adapters in the output
for name, *_ in TOPICS:
    f = f"{OUT}/{name}/metrics.json"
    if os.path.exists(f):
        m = json.load(open(f))
        print(name, "keep" if m["keep"] else "discard", m["base"]["answer_ppl"], "->", m["adapted"]["answer_ppl"],
              "| general", m["base"]["general_ppl"], "->", m["adapted"]["general_ppl"])
