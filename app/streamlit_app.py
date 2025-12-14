import streamlit as st
from agent.coordinator import Coordinator
from agent.researcher import load_vectorstore, get_embedder
from utils.llm_provider import get_chat_model
import asyncio
from agent.interviewer import debug_retrievers

def get_vector_count(vectordb):
    # Chroma
    if hasattr(vectordb, "_collection"):
        try:
            return vectordb._collection.count()
        except Exception:
            return "unknown (Chroma error)"

    # FAISS
    if hasattr(vectordb, "index"):
        try:
            return vectordb.index.ntotal
        except Exception:
            return "unknown (FAISS error)"

    # Fallback
    return "unknown (unsupported vectorstore)"

st.set_page_config(page_title="Interview Agent", layout="wide")
st.title("Interview Agent — Chat Mode (with probing follow-ups)")


# -----------------------------
# Sidebar setup
# -----------------------------
st.sidebar.header("Interview Setup")
role = st.sidebar.text_input("Role", "Software Engineer")
level = st.sidebar.selectbox("Level", ["Junior", "Mid", "Senior"])
n_questions = st.sidebar.slider("Number of Questions", 3, 10, 5)
followup_enabled = st.sidebar.checkbox("Enable probing follow-ups", value=True)
max_followups_per_question = st.sidebar.number_input(
    "Max follow-ups per question", min_value=1, max_value=3, value=1
)

# NEW — Global Debug Toggle
debug_mode = st.sidebar.checkbox("Enable Debug Logging", value=True)

def dprint(msg):
    """Print only when debug_mode=True."""
    if debug_mode:
        print(msg)
        st.sidebar.write("🔍 " + str(msg))

# -----------------------------
# Session state: initialize models on app start
# -----------------------------
if "initialized" not in st.session_state:
    st.session_state["initialized"] = True

    with st.spinner("Loading embeddings & vectorstore..."):
        st.session_state["embedder"] = get_embedder(fast=False)
        st.session_state["vectordb_kb"] = load_vectorstore(fast=False)
    vector_count = get_vector_count(st.session_state["vectordb_kb"])
    dprint(f"[DEBUG] Vectorstore loaded with {vector_count} vectors")

    with st.spinner("Loading chat model..."):
        st.session_state["chat_model"] = get_chat_model(temperature=0.2)

    st.success("Models loaded and ready!")
    dprint("[DEBUG] Models initialized successfully")

# Ensure embeddings & vectorstore always available
embedder = st.session_state.get("embedder")
vectordb_kb = st.session_state.get("vectordb_kb")

if embedder is None or vectordb_kb is None:
    with st.spinner("Reloading embeddings & vectorstore..."):
        st.session_state["embedder"] = get_embedder(fast=False)
        st.session_state["vectordb_kb"] = load_vectorstore(fast=False)
    embedder = st.session_state["embedder"]
    vectordb_kb = st.session_state["vectordb_kb"]
    dprint("[DEBUG] Reloaded embedder and vectordb")

# -----------------------------
# Debug retriever controls (calls debug_retrievers)
# -----------------------------
# st.sidebar.header("Debug Retriever")
# debug_query = st.sidebar.text_input("Debug query", "What is the best job?")
# debug_k = st.sidebar.number_input("Debug k", min_value=1, max_value=20, value=5)
# if st.sidebar.button("Run SimpleRetriever"):
#     try:
#         debug_retrievers(debug_query, int(debug_k), vectordb_kb)
#     except Exception as e:
#         st.sidebar.write("debug_retrievers failed:", e)

# -----------------------------
# Session state: Coordinator
# -----------------------------
if "coord" not in st.session_state:
    st.session_state["coord"] = Coordinator(role, level, n_questions)
    dprint(f"[DEBUG] Coordinator created with role={role}, level={level}, n_questions={n_questions}")

coord: Coordinator = st.session_state["coord"]

# -----------------------------
# Async runner helper
# -----------------------------
async def run_and_store(coro, key):
    """Run a coroutine and store result in session state if needed."""
    result = await coro
    st.session_state[key] = result
    return result

# -----------------------------
# Start Interview
# -----------------------------
if st.sidebar.button("Start Interview"):
    coord.role = role
    coord.level = level
    coord.n_questions = n_questions

    dprint(f"[DEBUG] Starting interview with role={role}, level={level}, n_questions={n_questions}")

    asyncio.run(coord.start_interview())

    if hasattr(coord, "subtopics"):
        dprint(f"[DEBUG] Subtopics generated: {coord.subtopics}")

    st.rerun()

# -----------------------------
# Conversation Display
# -----------------------------
st.header("Conversation")

if not coord.conv:
    st.info("Press Start Interview to begin.")
else:
    for idx, turn in enumerate(coord.conv):
        st.markdown(
            f"**Q{idx+1}{' (follow-up)' if turn.get('is_followup') else ''}:** {turn['q']}"
        )
        st.write("**A:**", turn["a"] or "(no answer yet)")
        dprint(f"[DEBUG] Turn {idx} | Q: {turn['q']} | A: {turn['a']}")

    cur_idx = coord.current_q
    if cur_idx is not None:
        cur_turn = coord.conv[cur_idx]

        main_qs_answered = len(
            [t for t in coord.conv if t.get("a") and not t.get("is_followup")]
        )
        st.progress(main_qs_answered / coord.n_questions)

        dprint(f"[DEBUG] Current question index: {cur_idx}, answered main questions: {main_qs_answered}")

        answer = st.text_area(
            "Your answer:",
            value="",
            key=f"answer_{cur_idx}",
            height=120,
        )

        if st.button("Submit Answer", key=f"submit_{cur_idx}"):
            with st.spinner("Analyzing answer..."):
                dprint(f"[DEBUG] Submitting answer for Q{cur_idx}: {answer[:80]}...")
                dprint(f"[DEBUG] followup_enabled={followup_enabled}, max_followups_per_question={max_followups_per_question}")

                asyncio.run(
                    coord.answer_question(
                        answer,
                        followup_enabled=followup_enabled,
                        max_followups_per_question=max_followups_per_question,
                    )
                )
            st.rerun()

# -----------------------------
# Final scoring
# -----------------------------
if coord.done:
    st.success("Interview finished! Generating evaluation...")

    dprint(f"[DEBUG] Interview finished. Total questions: {len(coord.conv)}")

    transcript = "\n".join(
        [f"Q: {t['q']}\nA: {t['a']}" for t in coord.conv if t.get("a")]
    )
    feedbacks = [t.get("feedback") for t in coord.conv if t.get("feedback")]

    st.subheader("Transcript")
    st.code(transcript)
    st.subheader("Feedbacks")

    for fb in feedbacks:
        st.json(fb)
        dprint(f"[DEBUG] Feedback: {fb}")
