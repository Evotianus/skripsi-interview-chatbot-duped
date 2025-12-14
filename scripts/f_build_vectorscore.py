# scripts/build_vectorscore.py
import json
from pathlib import Path
import numpy as np
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OllamaEmbeddings, HuggingFaceEmbeddings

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

    # --- Multi-view embeddings ---
    embed_semantic = OllamaEmbeddings(model="nomic-embed-text")
    embed_technical = HuggingFaceEmbeddings(model_name="microsoft/codebert-base")

    def multi_view_embed(texts):
        sem_vecs = embed_semantic.embed_documents(texts)
        tech_vecs = embed_technical.embed_documents(texts)
        combined = [np.concatenate([np.array(s), np.array(t)]).tolist() for s, t in zip(sem_vecs, tech_vecs)]
        return combined

    # --- Dual representation (Q+A) ---
    texts = [f"Q: {it['question']} A: {it['answer']}" for it in items]
    embeddings = multi_view_embed(texts)
    text_embeddings = list(zip(texts, embeddings))  # <-- IMPORTANT: list of tuples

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
        embedding=embed_semantic,  # you still need an Embeddings object
        metadatas=metadatas
    )

    OUTDIR.mkdir(parents=True, exist_ok=True)
    vectordb.save_local(str(OUTDIR))

    print(f"✅ Saved vectorstore to {OUTDIR}")

if __name__ == "__main__":
    main()
