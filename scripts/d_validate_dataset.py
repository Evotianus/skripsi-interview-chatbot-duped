# scripts/check_dataset.py
import json
from pathlib import Path
from collections import Counter
from statistics import mean

ROOT = Path(__file__).resolve().parent.parent
PATH = ROOT / "data" / "merged" / "dataset.jsonl"

if not PATH.exists():
    raise SystemExit("dataset not found; run build_dataset.py first")

items = []
with open(PATH, encoding="utf-8") as f:
    for line in f:
        try:
            obj = json.loads(line)
            if "question" in obj and "answer" in obj:
                items.append(obj)
        except Exception:
            continue

print("✅ Total items:", len(items))

# Question length stats
lengths = [len(i["question"]) for i in items]
if lengths:
    print(
        "📝 Question length - min, mean, max:",
        min(lengths),
        round(mean(lengths), 1),
        max(lengths),
    )

# Role distribution
roles = Counter(i.get("role", "generic") for i in items)
print("👥 Top roles:", roles.most_common(10))

# Quality checks
bad = [
    i for i in items
    if len(i["question"]) < 10 or len(i["answer"]) < 20
]
print("⚠️ Bad items count:", len(bad))

# Sample
from random import sample
print("\n📌 Sample items:")
for s in sample(items, min(5, len(items))):
    print("---")
    print(f"Role: {s['role']} | Level: {s['level']}")
    print("Q:", s['question'])
    print("A:", s['answer'][:200], "...")
