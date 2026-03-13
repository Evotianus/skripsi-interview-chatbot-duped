import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)

from utils.llm_provider import get_chat_model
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
async def next_question(context: str, role: str, level: str, docs_as_param: tuple, subtopic: str = None, debug=True):
    docs = docs_as_param

    # Only use docs to extract WHAT the question should be about,
    # not to imply the candidate already knows the content.
    knowledge_context = (
        "\n".join([d.page_content for d in docs])
        if docs else ""
    )

    llm = get_chat_model()

    prompt = f"""
    You are an interview question generator.

    TASK:
    Generate the next interview question ONLY about this subtopic:
    {subtopic}

    REFERENCE (use as knowledge, not as assumption about candidate):
    {knowledge_context}

    LANGUAGE RULES:
    - The final question MUST be in Bahasa Indonesia.
    - Do NOT output English.
    - Do NOT translate technical programming terms that are commonly used in English.
    - Keep terms like API, database, thread, async, queue, stack, hash map, etc in English.

    INTERVIEW RULES:
    - DO NOT assume anything about the candidate's abilities. 
    - DO NOT say “based on your responses”. 
    - DO NOT reference previous answers. 
    - DO NOT praise, summarize, or infer understanding. 
    - Output EXACTLY one question.
    """

    resp = await llm.ainvoke([HumanMessage(content=prompt)])
    result = resp.content.strip().strip('"').strip("'")

    # if debug:
    #     debug_next_question(prompt, result, subtopic, role, level)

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

async def build_grading_points(answer_from_docs: str) -> str:
    llm = get_chat_model()
    prompt = f"""

You are an expert evaluator preparing grading points.

STRICT RULES:
- Use ONLY the TRUTH_ANSWER below.
- Do NOT use external knowledge.
- Extract ONLY the most IMPORTANT points (3–6 points max).
- Each point must be ATOMIC (one checkable idea).
- Avoid compound statements (no "and", "or", or multiple clauses).
- Do NOT explain or justify points.
- Do NOT assume the user answer contains this information.
- Write each point as a short, neutral requirement.

TRUTH_ANSWER:
<<<
{answer_from_docs}
>>>

TASK:
List the grading points as ONE LINE per point.

OUTPUT RULES:
- Output plain text only.
- One point per line.
- No numbering, bullets, or symbols.
- No extra text before or after.

"""
    llm_resp = await llm.ainvoke([HumanMessage(content=prompt)])
    return llm_resp.strip() if isinstance(llm_resp, str) else llm_resp.content.strip()

async def score_answer(question: str, answer: str, answer_from_docs: str, context: str = ""):
    llm = get_chat_model()
    if answer_from_docs is not "":
        grading_points = await build_grading_points(answer_from_docs)
    else:
        grading_points = ""
    prompt = f"""
    You are an expert technical interviewer and evaluator.

    CRITICAL LANGUAGE RULES (MUST FOLLOW):
    - ALL text must be in Bahasa Indonesia.
    - DO NOT output English sentences.
    - Technical programming terms must stay in English.
    - Violating language rules is NOT allowed.

    OUTPUT FORMAT RULE (STRICT):
    Return ONLY a valid JSON object with these fields:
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

    All JSON text must be in Bahasa Indonesia.

    QUESTION:
    {question}

    ANSWER:
    {answer}

    Strictly assess the quality of the answer based on the following rubrics (if exist):
    {grading_points}

    SCORING RULES:
    - Be strict. Vague, irrelevant, or very short answers score 0–2.
    - The answer must match important key points.
    - Missing reasoning or experience → low score.
    - Generic answers → low score.
    - need_followup = false ONLY if score ≥ 7.
    - raw_feedback must be 1–3 sentences only.
    - raw_feedback must be plain text.

    FINAL RULE:
    Return ONLY JSON.
    No explanation.
    No markdown.
    No extra text.
    """

    llm_resp = await llm.ainvoke([HumanMessage(content=prompt)])
    debug_score_input(prompt, llm_resp.content)
    return safe_parse_json(llm_resp.content)

def debug_score_input(prompt: StopAsyncIteration, llm_resp):
    print("\n===== DEBUG: SCORE INPUT =====")
    print(prompt)
    print("\n=================================")
    print("\n=================================")
    print("\n=================================")
    print(llm_resp)
    print("===== END DEBUG =====\n")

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
