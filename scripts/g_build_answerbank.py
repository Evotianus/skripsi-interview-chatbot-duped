# scripts/build_answerbank.py
import json
from pathlib import Path
import numpy as np
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OllamaEmbeddings, HuggingFaceEmbeddings
from langchain.embeddings.base import Embeddings  # updated import

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "data" / "merged" / "dataset.jsonl"
OUTDIR = ROOT / "data" / "answerbank"


# -----------------------------
# Custom multi-view embedding wrapper
# -----------------------------
class MultiViewEmbeddings(Embeddings):
    """Combine semantic (Ollama) + technical/code (HuggingFace) embeddings."""

    def __init__(self):
        self.embed_semantic = OllamaEmbeddings(model="nomic-embed-text")
        self.embed_technical = HuggingFaceEmbeddings(model_name="microsoft/codebert-base")

    def embed_documents(self, texts):
        sem_vecs = self.embed_semantic.embed_documents(texts)
        tech_vecs = self.embed_technical.embed_documents(texts)
        combined = [np.concatenate([s, t]) for s, t in zip(sem_vecs, tech_vecs)]
        return combined

    def embed_query(self, text):
        sem_vec = self.embed_semantic.embed_query(text)
        tech_vec = self.embed_technical.embed_query(text)
        return np.concatenate([sem_vec, tech_vec])


# -----------------------------
# Main
# -----------------------------
def main():
    if not DATASET.exists():
        raise SystemExit("Dataset not found. Run build_dataset.py first.")

    print(f"Loading dataset from {DATASET} ...")
    items = []
    with open(DATASET, encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
                if "answer" in obj:
                    items.append(obj)
            except Exception:
                continue

    print(f"Loaded {len(items)} items.")
    if not items:
        raise SystemExit("No items found in dataset!")

    # --- Only store answers ---
    texts = [it["answer"] for it in items]
    multi_view_embedder = MultiViewEmbeddings()
    embeddings = multi_view_embedder.embed_documents(texts)
    text_embeddings = list(zip(texts, embeddings))  # tuple list for FAISS

    metadatas = [
        {
            "role": it.get("role", "unknown"),
            "level": it.get("level", "unknown"),
            "raw": json.dumps(it, ensure_ascii=False)
        }
        for it in items
    ]

    print("Building AnswerBank FAISS ...")
    vectordb = FAISS.from_embeddings(
        text_embeddings=text_embeddings,
        embedding=multi_view_embedder,
        metadatas=metadatas
    )

    OUTDIR.mkdir(parents=True, exist_ok=True)
    vectordb.save_local(str(OUTDIR))

    print(f"✅ Saved AnswerBank to {OUTDIR}")


if __name__ == "__main__":
    main()
