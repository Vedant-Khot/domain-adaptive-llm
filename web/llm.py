"""LLM reviewer: Groq first, Mistral fallback. Returns parsed JSON. Advisor only: hard rules stay in code."""
import json, os, urllib.request
from pathlib import Path

PROVIDERS = [  # (name, url, key env var, model); both use the OpenAI-style chat format
    ("groq", "https://api.groq.com/openai/v1/chat/completions", "GROQ_API_KEY", "openai/gpt-oss-120b"),
    ("mistral", "https://api.mistral.ai/v1/chat/completions", "MISTRAL_API_KEY", "mistral-medium-latest"),
]
ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


def _load_env():
    if ENV_FILE.is_file():  # local dev; on Modal the keys come from the llm-keys secret
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            k, sep, v = line.partition("=")
            if sep and not k.startswith("#"):
                os.environ.setdefault(k.strip(), v.strip())


def ask_json(system, user, timeout=60):
    """Returns (dict, provider name). Raises RuntimeError if every provider fails."""
    _load_env()
    errors = []
    for name, url, key_var, model in PROVIDERS:
        key = os.environ.get(key_var)
        if not key:
            errors.append(f"{name}: no {key_var}")
            continue
        body = json.dumps({"model": model, "temperature": 0, "response_format": {"type": "json_object"},
                           "messages": [{"role": "system", "content": system + " Reply with one JSON object only."},
                                        {"role": "user", "content": user}]}).encode()
        req = urllib.request.Request(url, body, {"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                                                 "User-Agent": "llm-pipeline"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                content = json.loads(r.read())["choices"][0]["message"]["content"]
            return json.loads(content), name
        except Exception as e:  # timeout, rate limit, 5xx, bad JSON: try the next provider
            errors.append(f"{name}: {type(e).__name__}")
    raise RuntimeError("all reviewers failed: " + "; ".join(errors))


SCOPE_SYSTEM = ("You review the scope for adapting a small (1.7B) medical language model. Judge if the scope is a "
                "single disease or topic (good), too broad, or unsafe as a core use (e.g. drug dosing, emergencies). "
                'JSON keys: "verdict" ("ok"|"too_broad"|"unsafe"), "reason" (one sentence), '
                '"narrower" (a better scope string, or null), "synonyms" (up to 4 PubMed title/abstract search terms '
                'for the same topic, including the given one), "name" (the scope with spelling fixed, else as given), '
                '"test_word" (one lowercase word or short phrase a patient question about this topic would contain, '
                'e.g. "diabetes" for "type 2 diabetes").')
RECIPE_SYSTEM = ("You review a training recipe for adapting Qwen3-1.7B with LoRA to a medical topic, given the scope, "
                 "verified data sources and rule-based recipe. Flag real problems only (data too small/large, license "
                 'issues, mismatch with audience). JSON keys: "verdict" ("approve"|"change"), '
                 '"reasons" (list of short strings), "suggestions" (list of short strings).')


GENERAL_SCOPE_SYSTEM = ("You review the scope for adapting a small (1.7B) domain language model (e.g. finance, legal, code). "
                        "Judge if the scope is a focused topic (good), too broad, or unsafe as a core use. "
                        'JSON keys: "verdict" ("ok"|"too_broad"|"unsafe"), "reason" (one sentence), '
                        '"narrower" (a better scope string, or null), "synonyms" (up to 4 search terms for the topic), '
                        '"name" (the scope with spelling fixed, else as given), '
                        '"test_word" (one lowercase keyword a question about this topic would contain).')


def review_scope(disease, audience, domain_type="medical"):
    sys_p = SCOPE_SYSTEM if domain_type == "medical" else GENERAL_SCOPE_SYSTEM
    return ask_json(sys_p, json.dumps({"scope": disease, "audience": audience, "domain_type": domain_type}))


def review_recipe(scope, sources, recipe, warnings):
    return ask_json(RECIPE_SYSTEM, json.dumps({"scope": scope, "sources": sources, "recipe": recipe,
                                               "rule_warnings": warnings}, default=str))
