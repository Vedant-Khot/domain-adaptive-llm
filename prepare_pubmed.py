"""Download PubMed abstracts (NCBI E-utilities, stdlib only) into data/medical/{train,val}.txt."""
import argparse, http.client, json, random, time, urllib.parse, urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"


def get(endpoint, **params):
    url = EUTILS + endpoint + "?" + urllib.parse.urlencode(params)
    for attempt in range(5):  # NCBI sometimes drops connections mid-response; retry with backoff
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except (OSError, http.client.HTTPException) as e:
            if attempt == 4:
                raise
            print(f"retry {attempt + 1} after {type(e).__name__}")
            time.sleep(2 ** attempt)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--query", default="hasabstract[text] AND english[lang] AND medline[sb]")
    p.add_argument("--n", type=int, default=5000, help="number of abstracts")
    p.add_argument("--out", default="data/medical")
    p.add_argument("--years", default="", help="e.g. 2000-2024: spread --n across years for diverse data")
    p.add_argument("--exclude_year", type=int, default=2015, help="held out for evaluate.py")
    a = p.parse_args()

    if a.years:
        lo, hi = map(int, a.years.split("-"))
        years = [y for y in range(lo, hi + 1) if y != a.exclude_year]
        queries = [(f"{a.query} AND {y}[dp]", a.n // len(years)) for y in years]
    else:
        queries = [(a.query, a.n)]

    abstracts = []
    for query, n in queries:
        s = json.loads(get("esearch.fcgi", db="pubmed", term=query, retmax=0, usehistory="y", retmode="json"))["esearchresult"]
        n = min(n, int(s.get("count", 0)), 9999)  # PubMed errors if retstart >= count or >= 10000
        for start in range(0, n, 200):
            abstracts += fetch_batch(s, start, min(200, n - start))
            print(f"fetched {len(abstracts)} abstracts")
            time.sleep(0.4)  # NCBI allows 3 requests/s without an API key

    abstracts = list(dict.fromkeys(abstracts))  # drop exact duplicates
    random.Random(0).shuffle(abstracts)  # so the val split covers every year
    split = int(len(abstracts) * 0.9)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "train.txt").write_text("<|endoftext|>".join(abstracts[:split]), encoding="utf-8")
    (out / "val.txt").write_text("<|endoftext|>".join(abstracts[split:]), encoding="utf-8")
    print(f"wrote {split} train / {len(abstracts) - split} val abstracts to {out}")


def fetch_batch(s, start, size):
    root = ET.fromstring(get("efetch.fcgi", db="pubmed", query_key=s["querykey"], WebEnv=s["webenv"],
                             retstart=start, retmax=size, retmode="xml"))
    abstracts = []
    for art in root.iter("Article"):
        text = " ".join("".join(t.itertext()) for t in art.iter("AbstractText")).strip()
        if text:
            title = "".join(art.find("ArticleTitle").itertext()) if art.find("ArticleTitle") is not None else ""
            abstracts.append(f"{title}\n{text}")
    return abstracts


if __name__ == "__main__":
    main()
