import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
from pathlib import Path
from functools import lru_cache
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OllamaEmbeddings

ROOT = Path(__file__).resolve().parent.parent
VECTOR_PATH = ROOT / "data"

# ----------------------------
# Global singletons
# ----------------------------
_embedder = None
_vectordb_kb = None


# ----------------------------
# Embedding (SINGLE VIEW, PARAMS KEPT)
# ----------------------------
def get_embedder(fast=False):
    """
    Single-view embedding.
    `fast` parameter is accepted for compatibility but ignored
    to preserve FAISS dimension consistency.
    """
    global _embedder
    if _embedder is None:
        _embedder = OllamaEmbeddings(model="nomic-embed-text")
    return _embedder


# ----------------------------
# Vectorstore loader
# ----------------------------
def load_vectorstore(fast=False):
    """
    Loads FAISS vectorstore containing interview Q&A embeddings.
    `fast` kept for compatibility.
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
    Parameters unchanged.
    """
    vectordb_kb = load_vectorstore(fast=fast)
    embedder = get_embedder(fast=fast)

    # --- Embed query (dimension-safe) ---
    query_vector = embedder.embed_query(subtopic)

    # --- Vector search ---
    docs = vectordb_kb.similarity_search_by_vector(query_vector, k=k)

    if debug:
        debug_research_subtopic(subtopic, k, fast, query_vector, docs)

    return tuple(docs)  # cache-safe


# ----------------------------
# Debug Helper
# ----------------------------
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
            print("Metadata:", getattr(d, "metadata", {}))
            content = getattr(d, "page_content", "")
            print(
                "Content:\n",
                content[:300],
                "..." if len(content) > 300 else "",
            )

    print("\n=== END DEBUG ===\n")
