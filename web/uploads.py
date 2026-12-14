"""User-uploaded training text: parse .txt / .csv / .jsonl into documents, check it, store it.

Uploads are training text only (never test data). Patient data is refused: a required checkbox plus a scan below.
"""
import csv, io, json, re

MAX_BYTES = 50 * 1024 * 1024
MIN_WORDS = 2000
TEXT_COLUMNS = ("text", "content", "body", "abstract", "article", "document", "passage")
# shortcut: regex scan catches obvious identifiers only, not names alone; a real PHI detector would be needed for clinics
PII = {
    "email address": r"[\w.+-]+@[\w-]+\.[\w.]+",
    "phone number": r"(?<!\d)(?:\+?\d{1,3}[ .-]?)?\(?\d{3}\)?[ .-]?\d{3}[ .-]?\d{4}(?!\d)",
    "US social security number": r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)",
    "date of birth": r"\b(?:DOB|D\.O\.B\.?|date of birth)\b",
    "medical record number": r"\b(?:MRN|medical record (?:no|number))\b",
}


def _rows_to_docs(rows):
    """Text column, or question + answer columns joined."""
    rows = [{(k or "").strip().lower(): (v or "") for k, v in r.items()} for r in rows if isinstance(r, dict)]
    if not rows:
        raise ValueError("no rows found")
    cols = rows[0].keys()
    col = next((c for c in TEXT_COLUMNS if c in cols), None)
    if col:
        return [str(r.get(col, "")) for r in rows]
    if "question" in cols and "answer" in cols:
        return [f"{r['question']}\n{r['answer']}" for r in rows]
    raise ValueError(f"need a column named one of {', '.join(TEXT_COLUMNS)}, or question + answer; found {', '.join(cols)}")


def parse(filename, data):
    """Bytes of an uploaded file -> list of documents. Raises ValueError with a message for the user."""
    if len(data) > MAX_BYTES:
        raise ValueError("file is larger than 50 MB")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError("file is not UTF-8 text")
    ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    if ext == "txt":
        docs = re.split(r"\n\s*\n", text)  # blank line = new document
    elif ext == "csv":
        docs = _rows_to_docs(csv.DictReader(io.StringIO(text)))
    elif ext == "jsonl":
        try:
            docs = _rows_to_docs([json.loads(line) for line in text.splitlines() if line.strip()])
        except json.JSONDecodeError as e:
            raise ValueError(f"bad JSON on a line: {e.msg}")
    else:
        raise ValueError("use a .txt, .csv or .jsonl file")
    docs = [re.sub(r"[ \t]+", " ", d.replace("<|endoftext|>", " ")).strip() for d in docs]
    docs = [d for d in docs if len(d) >= 20]
    words = sum(len(d.split()) for d in docs)
    if words < MIN_WORDS:
        raise ValueError(f"only {words:,} words of text; at least {MIN_WORDS:,} are needed to make a difference")
    return docs


def pii_found(docs):
    """Kinds of personal data seen in the text (empty list = none seen)."""
    text = "\n".join(docs)
    return [kind for kind, rx in PII.items() if re.search(rx, text, re.I)]


def summary(docs):
    return {"docs": len(docs), "words": sum(len(d.split()) for d in docs), "samples": [d[:300] for d in docs[:3]]}


def save(path, docs):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("<|endoftext|>".join(docs), encoding="utf-8")  # same format as data/domain/train.txt


def parse_qa(filename, data):
    """Extract structured {question, answer, context?} rows if .csv/.jsonl has question+answer columns."""
    ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    if ext not in ("csv", "jsonl"):
        return []
    text = data.decode("utf-8-sig")
    rows = list(csv.DictReader(io.StringIO(text))) if ext == "csv" else [
        json.loads(line) for line in text.splitlines() if line.strip()
    ]
    out = []
    for r in rows:
        if not isinstance(r, dict):
            continue
        low = {(k or "").strip().lower(): str(v or "").strip() for k, v in r.items()}
        if low.get("question") and low.get("answer"):
            out.append({"question": low["question"], "answer": low["answer"], "context": low.get("context", "")})
    return out


def save_sft(path, pairs):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(p) for p in pairs), encoding="utf-8")
