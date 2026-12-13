# Pipeline: how to run

## Scripts

| Script | Role |
|---|---|
| `prepare_pubmed.py` | Downloads PubMed abstracts through the NCBI E-utilities API (stdlib only). It filters to `medline[sb]` journal articles, removes exact duplicates, shuffles, splits 90/10, and writes `data/medical/{train,val}.txt` |
| `adapt.py` | Loads GPT-2 into `llm_core.GPTModel`. It measures val perplexity before and after training, trains with `train_model`, asserts that perplexity dropped, and saves `checkpoints/<domain>-<model>.pt` |
| `evaluate.py` | Compares base GPT-2 with the adapted model: perplexity on **unseen** domain text (2015 abstracts) and on general text, plus samples for 3 medical prompts and 1 general prompt |
| `kaggle_kernel/run.py` | Kaggle entry point: copies the code from the attached dataset, then runs prepare → adapt → evaluate |

## Flow

```
prepare_pubmed.py ──► data/medical/{train,val}.txt
                          │
adapt.py ──────────────► checkpoints/medical-gpt2.pt   (BEFORE/AFTER ppl + assert)
                          │
evaluate.py ───────────► base vs adapted table: domain (unseen) ppl, general ppl, samples
```

## Key flags

```
prepare_pubmed.py --years 2000-2024 --n 20000      # spread across years; 2015 excluded (test year)
                  --exclude_year 2015 --query "..." --out data/medical
adapt.py          --domain medical --model gpt2|gpt2-medium --epochs 1 --lr 2e-5 --batch 8 --ctx 256
evaluate.py       --ckpt <path> --domain_test data/medical_test --general data/general/the-verdict.txt
```

## Test data (held out)

- `data/medical_test/`: 265 abstracts from **2015**. Training never uses that year.
- `data/general/the-verdict.txt`: a short story, about 5k tokens. Too small to give a reliable number (see [qa.md](qa.md#q-why-is-the-44-number-noisy)).

## Running on Kaggle (CLI)

One-time setup: install the `kaggle` CLI and put the API token in `C:\Users\Admin\.kaggle\access_token`. Phone verification on the Kaggle account is **required** for internet access in kernels.

```bash
# 1. code → private dataset (zip must keep the data/ folder structure)
powershell Compress-Archive -Path llm_core, prepare_pubmed.py, adapt.py, evaluate.py, data -DestinationPath kaggle_ds/llm-medical.zip -Force
python -m kaggle datasets version -p kaggle_ds -m "message"
# 2. run
python -m kaggle kernels push -p kaggle_kernel          # GPU + internet set in kernel-metadata.json
python -m kaggle kernels status vedant3khot/medical-gpt2-adapt
python -m kaggle kernels output vedant3khot/medical-gpt2-adapt -p kaggle_out_vN
```

- Dataset: `vedant3khot/llm-medical`. Kernel: `vedant3khot/medical-gpt2-adapt` (both private).
- The CLI can't cancel a run. Pushing a new version replaces a queued one.
- Run heavy jobs on Kaggle: the local PC runs low on memory, and Claude Code has stopped background jobs because of it.

## Known limits

- PubMed returns at most 9,999 results per search, so `--years` splits the query by year.
- Searches limited to one year return book chapters first, hence the `medline[sb]` filter.
- No near-duplicate removal (exact duplicates only).
- No mixed precision. Lower `--batch` for gpt2-medium.

## Web interface (`web/app.py`)

```
python web/app.py   →  http://127.0.0.1:5000
```
| Page | Status | How it works |
|---|---|---|
| Results (`/`) | ✅ | Reads `results.json`; green/red against the targets; links to `docs/experiments/vN.md` |
| Ask (`/ask`) | ✅ first version | BM25 search (`web/ask.py`, stdlib) over the 19,876 v5 abstracts, top 3 as sources; the v5 GPT-2 answers from the top source. GPT-2 can't follow context well, so **answers are weak; the sources are the useful part**. Swap in Qwen3 + LoRA later |
| Docs (`/docs/...`) | ✅ | Renders `docs/*.md`; paths outside `docs/` are refused |
| New domain, Runs | planned | See [brainstorming §8](brainstorming.md#8-web-interface) |

The Ask page needs `kaggle_out_v5/data/medical/*.txt` and `kaggle_out_v5/checkpoints/medical-gpt2.pt`. Both are gitignored, so download them from the Kaggle kernel output (`kaggle kernels output`). The first question takes about 10 s while the index and model load.

## Deployment (Modal)

Live (password-protected): https://vedantkhot112--domain-adaptive-llm-web.us-east.modal.run

| Piece | Where |
|---|---|
| App | `modal_app.py`: CPU, 4 GB RAM, sleeps after 5 idle minutes (cold start about 20–40 s) |
| Model + abstracts | Modal Volume `medical-v5-assets` (`/checkpoints`, `/data`) |
| Password | Modal Secret `app-password` → `APP_PASSWORD` (HTTP Basic auth; any username) |

```bash
# Git Bash on Windows: stop path rewriting and the console encoding error first
export MSYS_NO_PATHCONV=1 PYTHONUTF8=1
modal volume put medical-v5-assets kaggle_out_v5/checkpoints /checkpoints   # only when the model changes
modal deploy modal_app.py                                                   # after code/docs changes
```
Hugging Face Spaces was dropped: free CPU Docker/Gradio Spaces now need PRO ($9/mo), and a Space created on ZeroGPU can't be switched to CPU.

## LLM reviewer (`web/llm.py`)

Mistral (`mistral-medium-latest`) first, **Groq** (`openai/gpt-oss-120b`) as fallback. Both use the OpenAI chat format with JSON output. Keys: `MISTRAL_API_KEY` and `GROQ_API_KEY`, in `.env` locally (gitignored) and in the Modal secret `llm-keys`.
On the New domain page it gives a scope verdict (`ok`, `too_broad` or `unsafe`, plus a narrower suggestion), PubMed synonyms (input-checked, then counted by code), and a recipe review (advice only). If both providers fail, the page continues with rules only.
