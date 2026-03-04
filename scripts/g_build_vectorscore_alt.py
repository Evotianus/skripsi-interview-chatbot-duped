# scripts/build_vectorscore.py
import json
from pathlib import Path
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "data" / "dataset_cleaned" / "dataset.jsonl"
OUTDIR = ROOT / "data" / "vectorscore"

def main():
    if not DATASET.exists():
        raise SystemExit("Dataset not found. Run build_dataset.py first.")

    print(f"Loading dataset from {DATASET} ...")
    items = []
    with open(DATASET, encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
                if "question" in obj and "answer" in obj:
                    items.append(obj)
            except Exception:
                continue

    print(f"Loaded {len(items)} items.")
    if not items:
        raise SystemExit("No items found in dataset!")

    # 🔥 Use BGE Large
    embed = HuggingFaceEmbeddings(
        model_name="BAAI/bge-large-en",
        model_kwargs={"device": "cuda"},  # change to "cuda" if you have GPU
        encode_kwargs={
            "normalize_embeddings": True  # IMPORTANT for cosine similarity
        }
    )

    texts = [f"Q: {it['question']} A: {it['answer']}" for it in items]

    print("Generating embeddings...")
    vectordb = FAISS.from_texts(
        texts=texts,
        embedding=embed,
        metadatas=[
            {
                "answer": it["answer"],
                "role": it.get("role", "unknown"),
                "level": it.get("level", "unknown"),
                "raw": json.dumps(it, ensure_ascii=False)
            }
            for it in items
        ]
    )

    OUTDIR.mkdir(parents=True, exist_ok=True)
    vectordb.save_local(str(OUTDIR))

    print(f"✅ Saved vectorstore to {OUTDIR}")

if __name__ == "__main__":
    main()