"""Download the v5 checkpoint and abstracts from the private HF repo into the paths web/ask.py expects."""
import os
from huggingface_hub import hf_hub_download

REPO = os.environ["ASSETS_REPO"]  # e.g. <user>/medical-gpt2-v5, set as a Space variable
for f in ("checkpoints/medical-gpt2.pt", "data/medical/train.txt", "data/medical/val.txt"):
    hf_hub_download(REPO, f, local_dir="kaggle_out_v5", token=os.environ.get("HF_TOKEN"))
    print("fetched", f)
