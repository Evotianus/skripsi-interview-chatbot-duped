# vectorstore_loader.py
from pathlib import Path
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OllamaEmbeddings, HuggingFaceEmbeddings
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
VECTORSCORE_DIR = ROOT / "data" / "vectorscore"
ANSWERBANK_DIR = ROOT / "data" / "answerbank"

_kb_store = None
_ab_store = None

class MultiViewEmbeddingsFAISS:
    def __init__(self):
        self.embed_semantic = OllamaEmbeddings(model="nomic-embed-text")
        self.embed_technical = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    def embed_documents(self, texts):
        sem_vecs = self.embed_semantic.embed_documents(texts)
        tech_vecs = self.embed_technical.embed_documents(texts)
        return [np.concatenate([s, t]) for s, t in zip(sem_vecs, tech_vecs)]

    def embed_query(self, text):
        sem_vec = self.embed_semantic.embed_query(text)
        tech_vec = self.embed_technical.embed_query(text)
        return np.concatenate([sem_vec, tech_vec])

    def __call__(self, text):
        return self.embed_query(text)

def load_vectorstores():
    global _kb_store, _ab_store

    if _kb_store is None:
        if not VECTORSCORE_DIR.exists():
            raise FileNotFoundError(f"KnowledgeBase vectorstore not found at {VECTORSCORE_DIR}")
        _kb_store = FAISS.load_local(
            str(VECTORSCORE_DIR),
            OllamaEmbeddings(model="nomic-embed-text"),
            allow_dangerous_deserialization=True
        )

    if _ab_store is None:
        if not ANSWERBANK_DIR.exists():
            raise FileNotFoundError(f"AnswerBank vectorstore not found at {ANSWERBANK_DIR}")
        _ab_store = FAISS.load_local(
            str(ANSWERBANK_DIR),
            MultiViewEmbeddingsFAISS(),
            allow_dangerous_deserialization=True
        )

    return _kb_store, _ab_store
