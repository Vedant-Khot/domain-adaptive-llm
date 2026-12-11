import glob, os, shutil, subprocess, sys
src = os.path.dirname(glob.glob("/kaggle/input/**/adapt.py", recursive=True)[0])
for name in ("llm_core", "adapt.py", "prepare_pubmed.py", "evaluate.py", "data"):
    p = os.path.join(src, name)
    (shutil.copytree if os.path.isdir(p) else shutil.copy)(p, os.path.join("/kaggle/working", name), **({"dirs_exist_ok": True} if os.path.isdir(p) else {}))
os.chdir("/kaggle/working")
run = lambda *a: subprocess.run([sys.executable, *a], check=True)
run("-m", "pip", "install", "-q", "tiktoken")
# fix 1: diverse data across years (2015 held out for evaluation)
run("prepare_pubmed.py", "--years", "2000-2024", "--n", "20000")
# fix 2: gentler training
run("adapt.py", "--domain", "medical", "--model", "gpt2", "--epochs", "1", "--lr", "2e-5")
run("evaluate.py", "--ckpt", "checkpoints/medical-gpt2.pt", "--general", "data/general/the-verdict.txt")
