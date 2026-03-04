import streamlit as st
from agent.coordinator import Coordinator
from agent.researcher import load_vectorstore, get_embedder
from utils.llm_provider import get_chat_model
import asyncio
from agent.interviewer import debug_retrievers

import subprocess
import os
import tempfile
import json
from pathlib import Path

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
st.sidebar.header("Debug Retriever")
debug_query = st.sidebar.text_input("Debug query", "What is the best job?")
debug_k = st.sidebar.number_input("Debug k", min_value=1, max_value=20, value=5)
if st.sidebar.button("Run SimpleRetriever"):
    try:
        debug_retrievers(debug_query, int(debug_k), vectordb_kb)
    except Exception as e:
        st.sidebar.write("debug_retrievers failed:", e)

# -----------------------------
# Evaluation (free local evaluator)
# -----------------------------
st.sidebar.header("Free Evaluation")
# Auto-discover candidate prediction files in common folders
search_dirs = [Path("data/processed"), Path("data/merged"), Path("data")]
candidates = []
for sd in search_dirs:
    if sd.exists():
        candidates += sorted([str(p) for p in sd.glob("*.jsonl")])

if not candidates:
    # fallback default path
    candidates = ["data/processed/test.jsonl"]

predictions_path = st.sidebar.selectbox("Predictions JSONL path", options=candidates)

embed_model = st.sidebar.text_input("Embedding model (optional)", value="sentence-transformers/all-MiniLM-L6-v2")

results_dir = Path("results")
results_dir.mkdir(parents=True, exist_ok=True)
out_path = str(results_dir / "eval_streamlit.jsonl")

if st.sidebar.button("Run Free Evaluation"):
    if not Path(predictions_path).exists():
        st.sidebar.error(f"Predictions file not found: {predictions_path}")
    else:
        cmd = [
            "python3",
            "scripts/evaluate_model_free.py",
            "--predictions",
            str(predictions_path),
            "--out",
            out_path,
            "--embed-model",
            embed_model,
        ]
        st.sidebar.write("Running:", " ".join(cmd))
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                st.error("Evaluation failed; see logs below")
                st.code(proc.stderr)
            else:
                st.success("Evaluation finished")
                st.code(proc.stdout)

                # show a few examples from the augmented output and visualize metrics
                if Path(out_path).exists():
                    rows = []
                    embed_vals = []
                    rouge_vals = []
                    with open(out_path, "r", encoding="utf-8") as f:
                        for i, line in enumerate(f):
                            try:
                                obj = json.loads(line)
                            except Exception:
                                continue
                            # collect per-sample metrics
                            ev = obj.get("embed_cosine")
                            rv = obj.get("rouge_l_f1")
                            if ev is not None:
                                try:
                                    ev = float(ev)
                                except Exception:
                                    ev = None
                            if rv is not None:
                                try:
                                    rv = float(rv)
                                except Exception:
                                    rv = None

                            if i < 50:
                                rows.append({
                                    "user_input": obj.get("user_input") or obj.get("input"),
                                    "response": obj.get("response"),
                                    "reference": obj.get("reference"),
                                    "embed_cosine": ev,
                                    "rouge_l_f1": rv,
                                })

                            if ev is not None:
                                embed_vals.append(ev)
                            if rv is not None:
                                rouge_vals.append(rv)

                    if rows:
                        st.subheader("Sample augmented results (first 50)")
                        st.table(rows)

                    # Simple visualizations
                    st.subheader("Evaluation Metrics — Visualizations")
                    col1, col2 = st.columns(2)
                    # Histogram of embedding cosine similarities
                    with col1:
                        st.write("Embedding Cosine Similarity")
                        if embed_vals:
                            try:
                                import numpy as _np
                                import pandas as _pd
                                import altair as _alt

                                df = _pd.DataFrame({"embed_cosine": embed_vals})
                                hist = (
                                    _alt.Chart(df)
                                    .mark_bar()
                                    .encode(
                                        _alt.X("embed_cosine:Q", bin=True),
                                        _alt.Y("count():Q"),
                                    )
                                )
                                st.altair_chart(hist, use_container_width=True)
                            except Exception:
                                # fallback to simple bar chart from numpy histogram
                                try:
                                    import numpy as _np
                                    counts, bins = _np.histogram(embed_vals, bins=20)
                                    chart_data = {str(round((bins[i]+bins[i+1])/2, 3)): int(counts[i]) for i in range(len(counts))}
                                    st.bar_chart(chart_data)
                                except Exception:
                                    st.write("Cannot render embedding histogram (missing plotting libs).")
                        else:
                            st.write("No embedding similarity values found in output.")

                    # Histogram of ROUGE-L F1
                    with col2:
                        st.write("ROUGE-L F1")
                        if rouge_vals:
                            try:
                                import numpy as _np
                                import pandas as _pd
                                import altair as _alt

                                df2 = _pd.DataFrame({"rouge_f1": rouge_vals})
                                hist2 = (
                                    _alt.Chart(df2)
                                    .mark_bar()
                                    .encode(
                                        _alt.X("rouge_f1:Q", bin=True),
                                        _alt.Y("count():Q"),
                                    )
                                )
                                st.altair_chart(hist2, use_container_width=True)
                            except Exception:
                                try:
                                    import numpy as _np
                                    counts, bins = _np.histogram(rouge_vals, bins=20)
                                    chart_data = {str(round((bins[i]+bins[i+1])/2, 3)): int(counts[i]) for i in range(len(counts))}
                                    st.bar_chart(chart_data)
                                except Exception:
                                    st.write("Cannot render ROUGE histogram (missing plotting libs).")
                        else:
                            st.write("No ROUGE-L F1 values found in output.")

                    # Scatter plot: embed vs rouge
                    st.write("Embedding vs ROUGE-L (scatter)")
                    if embed_vals and rouge_vals:
                        # pair up by index until one runs out
                        pairs = list(zip(embed_vals, rouge_vals))
                        try:
                            import pandas as _pd
                            import altair as _alt

                            df_pairs = _pd.DataFrame(pairs, columns=["embed_cosine", "rouge_f1"])[:500]
                            scatter = _alt.Chart(df_pairs).mark_circle(size=60).encode(
                                _alt.X("embed_cosine"), _alt.Y("rouge_f1"), _alt.Tooltip(["embed_cosine", "rouge_f1"]) )
                            st.altair_chart(scatter, use_container_width=True)
                        except Exception:
                            try:
                                import matplotlib.pyplot as _plt
                                _plt.figure(figsize=(6, 4))
                                xs = [p[0] for p in pairs[:1000]]
                                ys = [p[1] for p in pairs[:1000]]
                                _plt.scatter(xs, ys, alpha=0.6)
                                _plt.xlabel("embed_cosine")
                                _plt.ylabel("rouge_f1")
                                st.pyplot(_plt)
                            except Exception:
                                st.write("Cannot render scatter (missing plotting libs).")
                    else:
                        st.write("Not enough paired embed & rouge values to show scatter.")

                    # provide download
                    with open(out_path, "rb") as bf:
                        data_bytes = bf.read()
                        st.download_button("Download augmented results", data_bytes, file_name=Path(out_path).name)
        except Exception as e:
            st.error("Failed to run evaluation: " + str(e))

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
# track whether we're currently launching the interview; used to replace
# the button with a loading animation.
if "starting_interview" not in st.session_state:
    st.session_state["starting_interview"] = False

if st.session_state["starting_interview"]:
    # show a spinner in place of the button while work is running
    with st.spinner("Starting interview..."):
        pass  # spinner will be active until we flip the flag back
else:
    if st.sidebar.button("Start Interview", key="start_btn"):
        # user clicked -- flip flag, perform startup, then reset flag
        st.session_state["starting_interview"] = True
        coord.role = role
        coord.level = level
        coord.n_questions = n_questions

        dprint(f"[DEBUG] Starting interview with role={role}, level={level}, n_questions={n_questions}")

        # run async logic inside spinner block so user sees activity
        with st.spinner("Starting interview..."):
            asyncio.run(coord.start_interview())

        if hasattr(coord, "subtopics"):
            dprint(f"[DEBUG] Subtopics generated: {coord.subtopics}")

        st.session_state["starting_interview"] = False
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
