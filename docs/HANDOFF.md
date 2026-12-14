# Handoff: project state for a new machine (2026-12-14)

Read this first on a new PC or in a new Claude Code session. Details live in the other docs pages; this page says where things stand and how to carry on.

## Working rules (from the user)

1. **No implementation without an explicit go-ahead.** Brainstorm and explain first; build when the user says "build", "go ahead", "do it".
2. **Keep `docs/` up to date:** decisions → `decisions.md` (D1–D24 so far), runs → `experiments.md` + one page per experiment in `experiments/`, Q&A → `qa.md`, ideas → `brainstorming.md`.
3. Never paste or print API keys. Keys live in `.env` (gitignored) locally and in Modal secrets in the cloud.
4. Model weights and adapters are never committed (too big); they live on the Modal volume and in `colab_out/` (gitignored).

## What exists

| Part | Where | State |
|---|---|---|
| GPT-2 from scratch + continued pretraining (phase 1) | `llm_core/`, `adapt.py`, `evaluate.py` | Done. v5 best: medical −19%, general +23%. See `experiments/v1–v5.md` |
| Qwen3-0.6B + LoRA per topic (phase 3) | `train_lora.py` | Works. Heart failure −17%, hypertension −18%, general English *improved* ~15%. See `experiments/adapters.md` |
| Routing: one adapter per topic (D20) | `web/ask.py` | Live. Keyword match picks the adapter; no match → base model |
| Web app (Flask) | `web/` | Live on Modal: Results, Ask, Train, New domain, Docs |
| LLM reviewer (Groq first, Mistral fallback) | `web/llm.py` | Groq works; Mistral needs a paid plan |
| Train page: Kaggle runs started from the website | `web/train.py`, `kaggle_adapters/run.py` | Deployed; not yet tried end to end by the user |
| New domain: spelling fix, narrower-scope button, Start training, MedlinePlus for patients, dataset suggestions | `web/app.py`, `web/scope.py` | Deployed |
| **Dataset upload** (.txt/.csv/.jsonl, PII scan, add-or-only) | `web/uploads.py`, `train_lora.py --extra_data` | **Built and tested (30 tests), not yet deployed to Modal** |

## Cloud accounts and secrets (names only)

- **GitHub:** `Vedant-Khot/domain-adaptive-llm`.
- **Modal:** app `domain-adaptive-llm`, live at `https://vedantkhot112--domain-adaptive-llm-web.us-east.modal.run` (password protected).
  - Volume `medical-v5-assets`: `/data` (PubMed abstracts for Ask search), `/adapters/<topic>/` (live LoRA adapters), `/train_jobs`, `/uploads`.
  - Secrets: `app-password` (APP_PASSWORD), `llm-keys` (GROQ_API_KEY, MISTRAL_API_KEY, KAGGLE_API_KEY).
  - Deploy: `modal deploy modal_app.py` (on Windows Git Bash: `export MSYS_NO_PATHCONV=1 PYTHONUTF8=1` first).
- **Kaggle:** account `vedantkhot` (phone verified, GPU works). Old account `vedant3khot` holds the GPT-2 runs.
- **Local `.env`** (not in git): GROQ_API_KEY, MISTRAL_API_KEY. Kaggle token in `~/.kaggle/access_token`.

## In flight

- Kaggle `vedantkhot/qwen3-lora-adapters` version 5: retraining **diabetes, asthma, depression** (batch 2 × accum 8 fix). Was still QUEUED at handoff. When done: `kaggle kernels output vedantkhot/qwen3-lora-adapters -p colab_out/kaggle5`, check `metrics.json` keep flags, copy kept adapters to the volume (`modal volume put medical-v5-assets <dir> /adapters/<topic>`), update `results.json` + `experiments/adapters.md`, redeploy.
- The two kept adapters (heart_failure, hypertension) are on the Modal volume and in `colab_out/adapters/` on the old PC only.

## Next steps (open)

1. Deploy the dataset upload feature (`modal deploy modal_app.py`) and try it.
2. Collect the 3 retrained adapters (above).
3. Check whether MedlinePlus pages make patient answers friendlier (next adapter run with `--audience patients`).
4. Ideas not built: live MedQuAD test-question count for typed topics; PubMed Central open-access text; answer-quality check by the reviewer; Runs history page.

## New PC with an RTX 5060 (local GPU)

The RTX 5060 (Blackwell, 8 GB) can train the 0.6B LoRA adapters locally instead of Kaggle/Colab.

```bash
git clone https://github.com/Vedant-Khot/domain-adaptive-llm.git && cd domain-adaptive-llm
python -m venv .venv && source .venv/Scripts/activate      # Windows Git Bash
pip install torch --index-url https://download.pytorch.org/whl/cu128   # Blackwell needs CUDA 12.8+ builds
pip install -r requirements.txt datasets
python -c "import torch; print(torch.cuda.get_device_name(0))"
python train_lora.py --disease "asthma" --test_term asthma --out out/asthma
```

- 8 GB is less than a T4's 15 GB: if memory runs out, lower `per_device_train_batch_size` to 1 and raise `gradient_accumulation_steps` to 16 in `train_lora.py` (same 16 per step), or cut `--ctx` to 256.
- Recreate `.env` with the reviewer keys and `~/.kaggle/access_token` by hand; they are not in git.
- Run tests: `python -m pytest -q tests`.
