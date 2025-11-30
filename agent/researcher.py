import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import os
import numpy as np
from pathlib import Path
from functools import lru_cache
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OllamaEmbeddings, HuggingFaceEmbeddings
import numpy as np
from langchain.embeddings.base import Embeddings
from typing import List


class MultiViewEmbeddings(Embeddings):
    """Combine semantic (Ollama or HF MiniLM) + technical (CodeBERT) embeddings."""

    def __init__(self, fast: bool = False):
        if not fast:
            try:
                self.embed_semantic = OllamaEmbeddings(model="nomic-embed-text")
                self._using_ollama = True
            except Exception:
                # fallback to HF MiniLM if Ollama not available
                self.embed_semantic = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
                self._using_ollama = False
        else:
            self.embed_semantic = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
            self._using_ollama = False

        self.embed_technical = HuggingFaceEmbeddings(model_name="microsoft/codebert-base")

    def embed_documents(self, texts: List[str]):
        sem_vecs = self.embed_semantic.embed_documents(texts)
        tech_vecs = self.embed_technical.embed_documents(texts)
        combined = [np.concatenate([np.array(s), np.array(t)]) for s, t in zip(sem_vecs, tech_vecs)]
        return combined

    def embed_query(self, text: str):
        sem_vec = self.embed_semantic.embed_query(text)
        tech_vec = self.embed_technical.embed_query(text)
        return np.concatenate([np.array(sem_vec), np.array(tech_vec)])

ROOT = Path(__file__).resolve().parent.parent
VECTOR_PATH = ROOT / "data"

# ----------------------------
# Global singletons for embeddings & vectorstore
# ----------------------------
_embedder = None
_vectordb_kb = None


def get_embedder(fast=False):
    """
    Returns a single-view embedding model.
    If fast=True, use MiniLM for speed, otherwise use Ollama nomic-embed-text.
    """
    global _embedder
    if _embedder is None:
        if fast:
            from sentence_transformers import SentenceTransformer
            _embedder = SentenceTransformer("all-MiniLM-L6-v2")
        else:
            # Return the MultiViewEmbeddings wrapper so runtime queries use the
            # same combined embedding that the FAISS index expects.
            _embedder = MultiViewEmbeddings(fast=False)
    return _embedder


def load_vectorstore(fast=False):
    """
    Loads FAISS vectorstore containing interview Q&A embeddings.
    """
    global _vectordb_kb
    if _vectordb_kb is not None:
        return _vectordb_kb

    embedder = get_embedder(fast=fast)
    kb_path = VECTOR_PATH / "vectorscore"

    if not kb_path.exists():
        raise RuntimeError(
            "KnowledgeBase vectorstore not found. Run: python -m scripts.build_vectorscore"
        )

    _vectordb_kb = FAISS.load_local(
        str(kb_path),
        embedder,
        allow_dangerous_deserialization=True,
    )
    return _vectordb_kb


# ----------------------------
# Research Subtopic (Single-View)
# ----------------------------

@lru_cache(maxsize=1024)
def research_subtopic(subtopic: str, k=3, fast=False, debug=False):
    """
    Retrieve relevant knowledge documents using single-view embedding.
    """
    vectordb_kb = load_vectorstore(fast=fast)

    # --- Embed the query using SAME method as vectorstore ---
    embedder = get_embedder(fast=fast)
    query_vector = embedder.embed_query(subtopic)

    # --- Search by vector ---
    docs = vectordb_kb.similarity_search_by_vector(query_vector, k=k)

    if debug:
        debug_research_subtopic(subtopic, k, fast, query_vector, docs)

    return tuple(docs)  # For caching


def debug_research_subtopic(subtopic, k, fast, query_vector, docs):
    """Debug printout for verifying retrieval."""
    print("\n=== DEBUG: research_subtopic ===")
    print(f"Subtopic: {subtopic}")
    print(f"Top-k: {k}")
    print(f"Fast mode: {fast}")

    print("\n--- Query Embedding ---")
    print("Vector shape:", np.shape(query_vector))
    print("Sample values:", query_vector[:5])

    print("\n--- Retrieved Documents ---")
    if not docs:
        print("No documents found.")
    else:
        for i, d in enumerate(docs):
            print(f"\nDoc {i+1}:")
            print("Metadata:", getattr(d, 'metadata', {}))
            content = getattr(d, 'page_content', '')
            print("Content:\n", content[:300], "..." if len(content) > 300 else "")

    print("\n=== END DEBUG ===\n")
