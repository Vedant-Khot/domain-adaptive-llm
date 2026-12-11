"""
Web app for the IMDb sentiment classifier.

Setup (once):
    pip install torch tiktoken flask
    pip install --no-deps llms_from_scratch

Run:
    1. Put imdb_classifier.pth in the same folder as this file.
    2. python app.py
    3. Open http://127.0.0.1:5000 in your browser.
"""
import torch
import torch.nn as nn
import tiktoken
from flask import Flask, request, jsonify, render_template_string
from llms_from_scratch.ch04 import GPTModel

# ---- Must match the notebook settings ----
CONFIG = {
    "vocab_size": 50257,
    "context_length": 1024,
    "drop_rate": 0.0,
    "qkv_bias": True,
    "emb_dim": 768,
    "n_layers": 12,
    "n_heads": 12,
}
MAX_LENGTH = 256
PAD_TOKEN_ID = 50256
WEIGHTS_PATH = "imdb_classifier.pth"
# ------------------------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = GPTModel(CONFIG)
model.out_head = nn.Linear(CONFIG["emb_dim"], 2)
model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device))
model.to(device).eval()
tokenizer = tiktoken.get_encoding("gpt2")
print(f"Model loaded on {device}")


@torch.no_grad()
def classify_review(text):
    ids = tokenizer.encode(text.replace("<br />", " "))[:MAX_LENGTH]
    ids += [PAD_TOKEN_ID] * (MAX_LENGTH - len(ids))
    x = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
    probs = torch.softmax(model(x)[:, -1, :], dim=-1)[0]
    return {"negative": probs[0].item(), "positive": probs[1].item()}


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Movie Review Sentiment</title>
<style>
  body { font-family: system-ui, sans-serif; background:#f4f5f7; margin:0; padding:24px; color:#1c1e21; }
  .card { max-width:640px; margin:40px auto; background:#fff; padding:28px; border-radius:14px; box-shadow:0 2px 12px rgba(0,0,0,.08); }
  h1 { margin:0 0 6px; font-size:1.5rem; }
  p.sub { margin:0 0 18px; color:#65676b; font-size:.95rem; }
  textarea { width:100%; height:160px; padding:12px; font:inherit; border:1px solid #ccd0d5; border-radius:8px; box-sizing:border-box; resize:vertical; }
  button { margin-top:12px; padding:10px 22px; font:inherit; font-weight:600; color:#fff; background:#2563eb; border:0; border-radius:8px; cursor:pointer; }
  button:disabled { opacity:.6; cursor:wait; }
  #result { margin-top:22px; display:none; }
  .label { font-size:1.3rem; font-weight:700; }
  .pos { color:#15803d; } .neg { color:#b91c1c; }
  .bar { height:14px; background:#e5e7eb; border-radius:7px; overflow:hidden; margin-top:10px; }
  .bar > div { height:100%; background:#15803d; transition:width .4s; }
  .small { color:#65676b; font-size:.85rem; margin-top:6px; }
</style>
</head>
<body>
<div class="card">
  <h1>Movie Review Sentiment</h1>
  <p class="sub">Paste a movie review. A finetuned GPT-2 model will say if it is positive or negative.</p>
  <textarea id="text" placeholder="e.g. A beautiful film with great acting, though the ending felt rushed."></textarea>
  <button id="btn" onclick="go()">Analyze</button>
  <div id="result">
    <div class="label" id="label"></div>
    <div class="bar"><div id="fill"></div></div>
    <div class="small" id="detail"></div>
  </div>
</div>
<script>
async function go() {
  const text = document.getElementById("text").value.trim();
  if (!text) return;
  const btn = document.getElementById("btn");
  btn.disabled = true; btn.textContent = "Analyzing...";
  try {
    const r = await fetch("/predict", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({text})
    });
    const d = await r.json();
    const pos = d.positive, isPos = pos >= 0.5;
    const label = document.getElementById("label");
    label.textContent = isPos ? "Positive" : "Negative";
    label.className = "label " + (isPos ? "pos" : "neg");
    document.getElementById("fill").style.width = (pos * 100) + "%";
    document.getElementById("detail").textContent =
      "Positive: " + (pos * 100).toFixed(1) + "%   |   Negative: " + ((1 - pos) * 100).toFixed(1) + "%";
    document.getElementById("result").style.display = "block";
  } catch (e) {
    alert("Something went wrong: " + e);
  }
  btn.disabled = false; btn.textContent = "Analyze";
}
</script>
</body>
</html>"""

app = Flask(__name__)


@app.route("/")
def index():
    return render_template_string(PAGE)


@app.route("/predict", methods=["POST"])
def predict():
    text = (request.get_json(silent=True) or {}).get("text", "").strip()
    if not text:
        return jsonify({"error": "empty text"}), 400
    return jsonify(classify_review(text))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
