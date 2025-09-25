# scripts/preprocess_dataset.py
import json
import re
from pathlib import Path
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "data" / "merged" / "dataset.jsonl"
OUT_DIR = ROOT / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

if not DATASET.exists():
    raise SystemExit("❌ dataset not found; run build_dataset.py first")

items = []
with open(DATASET, encoding="utf-8") as f:
    for line in f:
        try:
            obj = json.loads(line)
            if "question" in obj and "answer" in obj:
                items.append(obj)
        except Exception:
            continue

print(f"✅ Loaded {len(items)} items")

# --- cleaning function ---
def clean_text(txt: str) -> str:
    # Hapus numbering di awal kalimat (misalnya "1. ", "19. ")
    txt = re.sub(r"^\s*\d+\.\s*", "", txt)
    # Hapus numbering di setiap baris (kalau ada multiline)
    txt = re.sub(r"\n\s*\d+\.\s*", "\n", txt)
    # Hapus blok kode (``` ... ```)
    txt = re.sub(r"```.*?```", "", txt, flags=re.DOTALL)
    # Rapikan newline → jadi satu baris
    txt = txt.replace("\n", " ").strip()
    return txt

cleaned_items = []
for obj in items:
    q = clean_text(obj.get("question", "").strip())
    a = clean_text(obj.get("answer", "").strip())
    role = obj.get("role", "").strip() or "generic"
    level = obj.get("level", "").strip() or "unspecified"

    cleaned_items.append({
        "role": role,
        "level": level,
        "question": q,
        "answer": a
    })

# Deduplicate berdasarkan pertanyaan
seen = set()
unique_cleaned = []
for it in cleaned_items:
    q = it["question"].lower()
    if q not in seen:
        seen.add(q)
        unique_cleaned.append(it)

print(f"🧹 After cleaning & deduplication: {len(unique_cleaned)} items")

# Split train/val/test
train, temp = train_test_split(unique_cleaned, test_size=0.2, random_state=42)
val, test = train_test_split(temp, test_size=0.5, random_state=42)

splits = {"train": train, "val": val, "test": test}
for split, data in splits.items():
    out_file = OUT_DIR / f"{split}.jsonl"
    with open(out_file, "w", encoding="utf-8") as f:
        for it in data:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"💾 Saved {len(data)} items -> {out_file}")
