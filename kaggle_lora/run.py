import glob, os, shutil, subprocess, sys
src = os.path.dirname(glob.glob("/kaggle/input/**/train_lora.py", recursive=True)[0])
for name in ("train_lora.py", "prepare_pubmed.py", "data"):
    p = os.path.join(src, name)
    (shutil.copytree if os.path.isdir(p) else shutil.copy)(p, os.path.join("/kaggle/working", name), **({"dirs_exist_ok": True} if os.path.isdir(p) else {}))
os.chdir("/kaggle/working")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "peft", "transformers>=4.51", "datasets"], check=True)
subprocess.run([sys.executable, "train_lora.py", "--disease", "type 2 diabetes", "--test_term", "diabetes"], check=True)
