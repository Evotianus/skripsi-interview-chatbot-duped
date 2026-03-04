# scripts/build_dataset.py
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRAPED = ROOT / "data" / "scraped" / "scraped.jsonl"
KAGGLE   = ROOT / "data" / "kaggle" / "kaggle_dataset.jsonl"
OUT     = ROOT / "data" / "merged" / "dataset.jsonl"

col = []

def extract_qas(obj):
    """Normalize various formats into flat (q,a,role,level)."""
    role = obj.get("role") or "generic"
    level = obj.get("level") or "unspecified"

    results = []

    # Case 1: Direct scraped/simplified Q&A
    q = obj.get("question") or obj.get("q") or obj.get("prompt")
    a = obj.get("answer") or obj.get("ideal_answer") or obj.get("a") or obj.get("raw")
    if q and a:
        results.append({"role": role, "level": level, "question": q, "answer": a})

    # Case 2: Nested Interview Items (list)
    if "Interview Items" in obj and isinstance(obj["Interview Items"], list):
        for item in obj["Interview Items"]:
            q = item.get("question")
            a = item.get("ideal_answer") or item.get("answer")
            if q and a:
                results.append({"role": role, "level": level, "question": q, "answer": a})

    # Case 3: Numbered Interviews (Interview 1, Interview 2, etc.)
    for k, v in obj.items():
        if k.lower().startswith("interview") and isinstance(v, dict):
            q = v.get("question")
            a = v.get("ideal_answer") or v.get("answer")
            if q and a:
                results.append({"role": role, "level": level, "question": q, "answer": a})

    return results


for p in [SCRAPED, KAGGLE]:
    if p.exists():
        with open(p, encoding="utf-8") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    col.extend(extract_qas(obj))
                except Exception:
                    continue

# Ensure merged directory exists
OUT.parent.mkdir(parents=True, exist_ok=True)

# Save merged dataset
with open(OUT, "w", encoding="utf-8") as f:
    for it in col:
        f.write(json.dumps(it, ensure_ascii=False) + "\n")

print("Built dataset with", len(col), "items ->", OUT.resolve())
