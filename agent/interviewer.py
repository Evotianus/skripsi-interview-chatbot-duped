import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)

from utils.llm_provider import get_chat_model
from agent.researcher import research_subtopic
from langchain_core.messages import HumanMessage
import json
import streamlit as st
from agent.researcher import get_embedder
from langchain_core.documents import Document  # type: ignore
from langchain_core.retrievers import BaseRetriever  # type: ignore


def debug_retrievers(query: str, k: int, vectordb):
    print("\n=== DEBUG: debug_retrievers ===")
    print(f"Query: {query}")
    # Define SimpleRetriever per the user's snippet (use BaseRetriever when available)
    if BaseRetriever is not None:
        class SimpleRetriever(BaseRetriever):
            docs: list[Document]
            k: int = 5

            def _get_relevant_documents(self, query: str) -> list[Document]:
                return self.docs[: self.k]

            async def _aget_relevant_documents(self, query: str) -> list[Document]:
                return self.docs[: self.k]
    else:
        class SimpleRetriever:
            def __init__(self, docs=None, k=5):
                self.docs = docs or []
                self.k = k

            def _get_relevant_documents(self, query: str):
                return self.docs[: self.k]

    st.sidebar.write("🔧 Running debug_retrievers...")

    # Try to obtain documents from the vectorstore to feed the SimpleRetriever
    sample_docs = []
    try:
        sample_docs = vectordb.similarity_search(query, k=20)
    except AssertionError as e:
        # FAISS AssertionError often indicates embedding dimension mismatch
        st.sidebar.write("[debug_retrievers] similarity_search AssertionError (likely FAISS dim mismatch):", e)
        # Inspect index dims if available
        try:
            idx = getattr(vectordb, "index", None)
            idx_d = getattr(idx, "d", None)
            idx_nt = getattr(idx, "ntotal", None)
            st.sidebar.write(f"[debug_retrievers] FAISS index: d={idx_d}, ntotal={idx_nt}")
        except Exception:
            st.sidebar.write("[debug_retrievers] Could not inspect FAISS index attributes.")

        # Check current embedder vector length for the query
        embedder = st.session_state.get("embedder")
        try:
            if embedder is None:
                embedder = get_embedder(fast=False)
            try:
                emb = None
                if hasattr(embedder, "embed_query"):
                    emb = embedder.embed_query(query)
                elif hasattr(embedder, "embed_documents"):
                    emb = embedder.embed_documents([query])[0]
                emb_len = len(emb) if emb is not None else None
                st.sidebar.write(f"[debug_retrievers] Current embedder produced vector length: {emb_len}")
            except Exception as e2:
                st.sidebar.write("[debug_retrievers] Failed to produce embedding from current embedder:", e2)
        except Exception:
            st.sidebar.write("[debug_retrievers] Could not access embedder to compute vector length.")

        st.sidebar.write("[debug_retrievers] Dimension mismatch detected.\n - If the FAISS index was built with a different embedder, rebuild the index with the current embedder or set the app to use the original embedder (e.g., Ollama).")
        sample_docs = []
    except Exception as e:
        st.sidebar.write("[debug_retrievers] similarity_search failed:", e)
        # Try to extract docs from docstore if available
        try:
            docs_raw = getattr(vectordb, "docstore", None)
            if docs_raw is not None:
                # docstore._dict is internal but present in many implementations
                raw = getattr(docs_raw, "_dict", None)
                if raw:
                    sample_docs = list(raw.values())
        except Exception:
            sample_docs = []

    st.sidebar.write(f"[debug_retrievers] obtained {len(sample_docs)} sample docs")

    # Instantiate and call SimpleRetriever
    sr = SimpleRetriever(docs=sample_docs, k=k) if BaseRetriever is None else SimpleRetriever(docs=sample_docs, k=k)

    try:
        if hasattr(sr, "get_relevant_documents"):
            results = sr.get_relevant_documents(query)  # type: ignore
        else:
            results = sr._get_relevant_documents(query)  # type: ignore
    except Exception as e:
        st.sidebar.write("[debug_retrievers] retriever call failed:", e)
        try:
            # Try async variant synchronously if available
            import asyncio as _asyncio

            results = _asyncio.run(sr._aget_relevant_documents(query))  # type: ignore
        except Exception:
            results = []

    st.sidebar.write(f"[debug_retrievers] SimpleRetriever returned {len(results)} docs")
    for i, d in enumerate(results[:50], start=1):
        content = getattr(d, "page_content", None) or getattr(d, "content", None)
        if content is None and isinstance(d, dict):
            content = d.get("page_content") or d.get("content")
        metadata = getattr(d, "metadata", None) or (d if isinstance(d, dict) else {})
        # Show full content in a collapsible text area in the sidebar for inspection
        st.sidebar.markdown(f"**[debug_retrievers] Doc {i}**")
        st.sidebar.text_area(f"Doc {i} content (full)", value=(content or "(no content)"), height=200, key=f"dbg_doc_{i}")
        st.sidebar.write(f"[debug_retrievers] Doc {i} metadata:", metadata)
        # Also print full content to console (truncated to 2000 chars to avoid huge logs)
        print(f"[debug_retrievers] Doc {i} content (truncated 2000 chars): {(content or '')[:2000]}")
    return results

# -----------------------------
# Generate Next Interview Question
# -----------------------------
async def next_question(context: str, role: str, level: str, subtopic: str = None, debug = True):
    docs = research_subtopic(subtopic) if subtopic else None
    knowledge_context = "\n".join([d.page_content for d in docs]) if docs else ""

    llm = get_chat_model()
    prompt = f"""You are an interviewer for a {role} ({level}) position.

    Base your next question primarily on the following knowledge:
    {knowledge_context}

    Use the conversation below only to keep the flow:
    {context}

    Generate one clear, relevant interview question only."""

    resp = await llm.ainvoke([HumanMessage(content=prompt)])
    result = resp.content.strip()

    if debug:
        debug_next_question(prompt, result, subtopic, role, level)

    return result

def debug_next_question(prompt: str, response: str, subtopic: str, role: str, level: str):
    """Debug helper: print LLM prompt and response."""
    print("\n=== DEBUG: next_question ===")
    print(f"Subtopic: {subtopic}")
    print(f"Role: {role}")
    print(f"Level: {level}")
    print("\n--- Prompt Sent to LLM ---")
    print(prompt)
    print("\n--- LLM Response ---")
    print(response)
    print("\n=== END DEBUG ===\n")
# -----------------------------
# Score Candidate Answer
# -----------------------------
async def score_answer(question: str, answer: str, context: str = ""):
    llm = get_chat_model()
    prompt = f"""You are an expert interviewer and evaluator. A candidate has provided an answer to a question. 

Conversation context so far:
{context}

Question: {question}
Candidate's Answer: {answer}

Please evaluate the answer carefully and provide the following in JSON format:

{{
  "score": int,
  "strengths": str,
  "weaknesses": str,
  "suggestions": str,
  "need_followup": bool,
  "followup_question": str,
  "followup_reason": str,
  "raw_feedback": str
}}

**Important instructions:**
- If the answer merely repeats the question or is off-topic, give a low score and clearly explain why in Weaknesses.
- If the answer is vague, generic, or lacks examples, indicate it under Weaknesses and set need_followup=true.
- Be strict: the score should reflect how well the answer directly addresses the question and demonstrates understanding, not just general statements.

Respond only in JSON format."""

    llm_resp = await llm.ainvoke([HumanMessage(content=prompt)])
    return safe_parse_json(llm_resp.content)


# -----------------------------
# Safe JSON Parser
# -----------------------------
def safe_parse_json(resp: str):
    try:
        return json.loads(resp)
    except json.JSONDecodeError:
        # fallback: extract substring between { ... }
        start, end = resp.find("{"), resp.rfind("}")
        if start != -1 and end != -1:
            try:
                return json.loads(resp[start:end+1])
            except json.JSONDecodeError:
                return {"raw_feedback": resp}
        return {"raw_feedback": resp}


# -----------------------------
# Assess and Produce Follow-up
# -----------------------------
async def assess_and_followup(question: str, answer: str, context: str = "", followup_threshold: int = 7):
    llm = get_chat_model(temperature=0.0)
    prompt = f"""You are an experienced HR interviewer and evaluator.
You will be given a single question and the candidate's answer. Your task:
1) Evaluate the answer and give a numeric score between 1 (very poor) and 10 (excellent).
2) Briefly list strengths, weaknesses, and suggestions for improvement.
3) Decide whether a follow-up (probing) question is required, and **make sure the follow-up directly references the candidate's answer** rather than just rephrasing the original question.

Return your output as JSON:
{{
  "score": int,
  "strengths": str,
  "weaknesses": str,
  "suggestions": str,
  "need_followup": bool,
  "followup_question": str,
  "followup_reason": str
}}

Question: {question}
Candidate's Answer: {answer}
Conversation context (previous Q&A):
{context}

Be concise. If no follow-up is needed, set need_followup to false and followup_question to an empty string."""

    resp = await llm.ainvoke([HumanMessage(content=prompt)])
    parsed = safe_parse_json(resp.content.strip())

    # Apply defaults / ensure correct types
    parsed["score"] = int(parsed.get("score", 0))
    parsed["need_followup"] = bool(parsed.get("need_followup", False))
    parsed.setdefault("followup_question", "")
    parsed.setdefault("followup_reason", "")

    return parsed
