"""Domain-adaptive continued pretraining of GPT-2 on data/<domain>/{train,val}.txt."""
import argparse
from pathlib import Path
import torch
from llm_core.model import GPTModel, GPT_CONFIG_124M
from llm_core.load_gpt2 import load_hf_gpt2_weights
from llm_core.data import create_dataloader, get_bpe_tokenizer
from llm_core.train import train_model, calc_loss_loader
from llm_core.generate import generate_text_sampling

SIZES = {"gpt2": dict(emb_dim=768, n_layers=12, n_heads=12),
         "gpt2-medium": dict(emb_dim=1024, n_layers=24, n_heads=16)}
PROMPTS = {"medical": "Patients with type 2 diabetes who received"}


def sample(model, tok, prompt, device):
    idx = torch.tensor([tok.encode(prompt)], device=device)
    out = generate_text_sampling(model, idx, 40, model.cfg["context_length"], temperature=0.8, top_k=40)
    return tok.decode(out[0].tolist())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--domain", default="medical")
    p.add_argument("--model", default="gpt2", choices=SIZES)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--ctx", type=int, default=256)
    a = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(123)
    cfg = {**GPT_CONFIG_124M, **SIZES[a.model], "qkv_bias": True, "drop_rate": 0.0}  # GPT-2 weights use qkv bias
    model = load_hf_gpt2_weights(GPTModel(cfg), a.model, device).to(device)
    tok = get_bpe_tokenizer()

    d = Path("data") / a.domain
    train = create_dataloader(d.joinpath("train.txt").read_text(encoding="utf-8"), a.batch, a.ctx, a.ctx)
    val = create_dataloader(d.joinpath("val.txt").read_text(encoding="utf-8"), a.batch, a.ctx, a.ctx, shuffle=False, drop_last=False)

    prompt = PROMPTS.get(a.domain, "The")
    with torch.no_grad():
        before_loss, before_ppl = calc_loss_loader(val, model, device)
    print(f"BEFORE  val loss {before_loss:.3f}  ppl {before_ppl:.1f}\n  {sample(model, tok, prompt, device)!r}")

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.1)
    train_model(model, train, val, opt, device, a.epochs)

    with torch.no_grad():
        after_loss, after_ppl = calc_loss_loader(val, model, device)
    print(f"AFTER   val loss {after_loss:.3f}  ppl {after_ppl:.1f}\n  {sample(model, tok, prompt, device)!r}")
    assert after_ppl < before_ppl, "adaptation did not lower domain perplexity"

    Path("checkpoints").mkdir(exist_ok=True)
    torch.save(model.state_dict(), f"checkpoints/{a.domain}-{a.model}.pt")
    print(f"saved checkpoints/{a.domain}-{a.model}.pt")


if __name__ == "__main__":
    main()
