"""Compare base GPT-2 vs a domain checkpoint: perplexity on unseen domain text + general text, and samples."""
import argparse
from pathlib import Path
import torch
from llm_core.model import GPTModel, GPT_CONFIG_124M
from llm_core.load_gpt2 import load_hf_gpt2_weights
from llm_core.data import create_dataloader, get_bpe_tokenizer
from llm_core.train import calc_loss_loader
from adapt import SIZES, sample

PROMPTS = ["Patients with type 2 diabetes who received",
           "The most common side effect of chemotherapy is",
           "Myocardial infarction is caused by",
           "The weather today in London is"]  # last one: general text, checks forgetting


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="kaggle_out/checkpoints/medical-gpt2.pt")
    p.add_argument("--domain_test", default="data/medical_test")
    p.add_argument("--general", default="LLMs-from-scratch-main/ch02/01_main-chapter-code/the-verdict.txt")
    p.add_argument("--model", default="gpt2", choices=SIZES)
    a = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = get_bpe_tokenizer()
    cfg = {**GPT_CONFIG_124M, **SIZES[a.model], "qkv_bias": True, "drop_rate": 0.0}
    domain_text = "<|endoftext|>".join(f.read_text(encoding="utf-8") for f in sorted(Path(a.domain_test).glob("*.txt")))
    texts = {"domain (unseen)": domain_text, "general": Path(a.general).read_text(encoding="utf-8")}

    results = {}
    for name in ("base", "adapted"):
        torch.manual_seed(123)
        model = load_hf_gpt2_weights(GPTModel(cfg), a.model, device).to(device)
        if name == "adapted":
            model.load_state_dict(torch.load(a.ckpt, map_location=device))
        model.eval()
        with torch.no_grad():
            results[name] = {k: calc_loss_loader(create_dataloader(t, 4, 256, 256, shuffle=False), model, device)[1]
                             for k, t in texts.items()}
        print(f"\n=== {name} samples ===")
        for pr in PROMPTS:
            print(f"- {sample(model, tok, pr, device)!r}")
        del model

    print(f"\n{'text':<18}{'base ppl':>10}{'adapted ppl':>13}{'change':>9}")
    for k in texts:
        b, ad = results["base"][k], results["adapted"][k]
        print(f"{k:<18}{b:>10.1f}{ad:>13.1f}{(ad - b) / b:>+9.0%}")


if __name__ == "__main__":
    main()
