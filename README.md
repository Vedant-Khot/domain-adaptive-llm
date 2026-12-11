# Domain-Adaptive LLM (from-scratch GPT-2)

GPT-2 architecture implemented from scratch in PyTorch (`llm_core/`), loaded with OpenAI's pretrained weights,
and adapted to new domains by continued pretraining. First domain: medical (PubMed).

| Result (v5, GPT-2 124M) | Base | Adapted |
|---|---|---|
| Perplexity on unseen 2015 PubMed abstracts | 28.0 | 22.7 (−19%) |
| Perplexity on general text | 41.9 | 51.5 (+23%, forgetting) |

```bash
pip install -r requirements.txt
python prepare_pubmed.py --years 2000-2024 --n 20000
python adapt.py --domain medical --epochs 1 --lr 2e-5
python evaluate.py --ckpt checkpoints/medical-gpt2.pt --general data/general/the-verdict.txt
```

Full docs: [docs/](docs/README.md): architecture, pipeline, experiments, decisions, brainstorming, Q&A, next steps.
