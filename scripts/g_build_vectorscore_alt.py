# scripts/build_vectorscore.py
import json
from pathlib import Path
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OllamaEmbeddings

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

    # --- Single-view embeddings ---
    embed = OllamaEmbeddings(model="nomic-embed-text")

    # Page contents = "Q: ... A: ..."
    texts = [f"Q: {it['question']} A: {it['answer']}" for it in items]

    # Compute embeddings ONCE
    embeddings = embed.embed_documents(texts)

    # Create tuples (text, embedding)
    text_embeddings = list(zip(texts, embeddings))

    # Metadata unchanged
    metadatas = [
        {
            "answer": it["answer"],
            "role": it.get("role", "unknown"),
            "level": it.get("level", "unknown"),
            "raw": json.dumps(it, ensure_ascii=False)
        }
        for it in items
    ]

    print("Building FAISS vectorstore ...")
    vectordb = FAISS.from_embeddings(
        text_embeddings=text_embeddings,
        embedding=embed,        # still required by API
        metadatas=metadatas
    )

    OUTDIR.mkdir(parents=True, exist_ok=True)
    vectordb.save_local(str(OUTDIR))

    print(f"✅ Saved vectorstore to {OUTDIR}")

if __name__ == "__main__":
    main()
