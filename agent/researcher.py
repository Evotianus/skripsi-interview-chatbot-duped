import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import os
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
    Instantiate embedding model once.
    If fast=True, use lighter MiniLM embeddings instead of Ollama.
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
    Load FAISS KnowledgeBase vectorstore once and reuse.
    Returns: vectordb_kb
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
# Research Subtopic
# ----------------------------

embed_semantic = OllamaEmbeddings(model="nomic-embed-text")
embed_technical = HuggingFaceEmbeddings(model_name="microsoft/codebert-base")

@lru_cache(maxsize=1024)
def research_subtopic(subtopic: str, k=3, fast=False, debug=True):
    """
    Retrieve knowledge docs from KnowledgeBase related to subtopic.
    Cached for repeated queries.
    """
    vectordb_kb = load_vectorstore(fast=fast)

    # --- Embed the query the same way as the dataset ---
    sem_vec = embed_semantic.embed_query(subtopic)
    tech_vec = embed_technical.embed_query(subtopic)
    query_vector = np.concatenate([np.array(sem_vec), np.array(tech_vec)])

    # --- Search by vector ---
    docs = vectordb_kb.similarity_search_by_vector(query_vector, k=k)

    if debug:
        debug_research_subtopic(subtopic, k, fast, sem_vec, tech_vec, query_vector, docs)


    return tuple(docs)  # convert to tuple for caching

def debug_research_subtopic(subtopic, k, fast, sem_vec, tech_vec, query_vector, docs):
    """Print detailed debug info for research_subtopic()."""
    print("\n=== DEBUG: research_subtopic ===")
    print(f"Subtopic: {subtopic}")
    print(f"Top-k: {k}")
    print(f"Fast mode: {fast}")

    print("\n--- Embeddings ---")
    print(f"Semantic vector shape: {np.shape(sem_vec)}")
    print(f"Technical vector shape: {np.shape(tech_vec)}")
    print(f"Combined vector shape: {query_vector.shape}")
    print("Sample values:", query_vector[:5])

    print("\n--- Retrieved Documents ---")
    if not docs:
        print("No documents found.")
    else:
        for i, d in enumerate(docs):
            print(f"\nDoc {i+1}:")
            try:
                print("ID:", getattr(d, 'id', 'N/A'))
                print("Score:", getattr(d, 'score', 'N/A'))
                print("Metadata:", getattr(d, 'metadata', {}))
                print("Content:\n", getattr(d, 'page_content', 'N/A')[:300], 
                      "..." if len(getattr(d, 'page_content', '')) > 300 else "")
            except Exception as e:
                print(f"Error printing doc {i+1}: {e}")

    print("\n=== END DEBUG ===\n")