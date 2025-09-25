# scripts/scrape_interviews.py
import requests
from bs4 import BeautifulSoup
import json
from pathlib import Path
from duckduckgo_search import DDGS

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "scraped" / "scraped.jsonl"
OUT.parent.mkdir(parents=True, exist_ok=True)

# Search terms (expand as you like)
QUERIES = [
    "HR interview questions and answers",
    "Software engineer interview questions",
    "Data scientist interview questions",
    "Product manager interview questions",
    "Common job interview questions with answers",
]

def search_urls(query, max_results=10):
    urls = []
    with DDGS() as ddgs:
        for r in ddgs.text(query, max_results=max_results):
            if "href" in r:
                urls.append(r["href"])
    return urls

def scrape_page(url):
    try:
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
        r.raise_for_status()
    except Exception as e:
        print(f"[!] Failed to fetch {url}: {e}")
        return []

    soup = BeautifulSoup(r.text, "html.parser")
    items = []

    # Heuristics: find text that looks like a question
    for tag in soup.select("h1,h2,h3,strong,li,p"):
        text = tag.get_text(strip=True)
        if not text or "?" not in text:
            continue
        if len(text) < 15 or len(text) > 200:
            continue

        # Find an answer nearby
        ans = None
        nxt = tag.find_next_sibling(["p", "div"])
        if nxt:
            ans = nxt.get_text(strip=True)
        if ans and len(ans) > 20:
            items.append({"question": text, "answer": ans, "source": url})

    return items

def main():
    collected = []
    for q in QUERIES:
        urls = search_urls(q, max_results=10)
        print(f"🔎 Query '{q}' → {len(urls)} URLs")
        for u in urls:
            data = scrape_page(u)
            print(f"  {u} → {len(data)} Q&A")
            collected.extend(data)

    # Deduplicate by (question, answer)
    seen = set()
    final = []
    for item in collected:
        key = (item["question"], item["answer"])
        if key not in seen:
            seen.add(key)
            final.append(item)

    with open(OUT, "w", encoding="utf-8") as f:
        for it in final:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    print(f"\n✅ Saved {len(final)} Q&A items to {OUT.resolve()}")

if __name__ == "__main__":
    main()
