import streamlit as st
import asyncio
from llm_evaluation.coordinator_evaluation import EvaluationCoordinator
from agent.interviewer import score_answer

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="Interview Chatbot Debug",
    layout="wide"
)

st.title("🧪 Interview Chatbot – Debug Panel")
st.caption("Debug view untuk evaluasi RAG vs Non-RAG pada interview chatbot")

st.divider()

# =========================
# HARDCODED SUBTOPICS
# =========================
HARDCODED_SUBTOPICS = [
    "Program Complexity Measurement",
    "Quality Management",
    "Good Software Design",
    "Project Documentation",
    "Software Lifecycle Approaches",
]

# ============================================================
# 🔴 FULL HARDCODED EVALUATION DATA (SINGLE SOURCE OF TRUTH)
# ============================================================
# Semua dikontrol → tidak ada variansi user

eval_data = [
    {
        "subtopic": "program complexity measurement",
        "rag": {
            "question": "How is cyclomatic complexity used to measure program complexity?",
            "docs": [
                "Cyclomatic complexity measures the number of independent execution paths in a program.",
                "It is calculated using the formula M = E − N + 2P."
            ],
            "user_answer": (
                "Cyclomatic complexity measures how complex a program is by counting "
                "the number of independent paths. It helps estimate testing effort."
            )
        },
        "no_rag": {
            "question": "Explain cyclomatic complexity in software engineering.",
            "user_answer": (
                "Cyclomatic complexity is a metric to measure software quality."
            )
        }
    },
    {
        "subtopic": "quality management",
        "rag": {
            "question": "Why is quality management important in software engineering?",
            "docs": [
                "Quality management ensures that software meets requirements and minimizes defects."
            ],
            "user_answer": (
                "Quality management is important because it helps ensure software "
                "meets requirements and reduces errors."
            )
        },
        "no_rag": {
            "question": "What is quality management in software projects?",
            "user_answer": (
                "Quality management is about making sure the software is good."
            )
        }
    },
    {
        "subtopic": "good software design",
        "rag": {
            "question": "What principles define good software design?",
            "docs": [
                "Good software design emphasizes modularity, maintainability, and scalability."
            ],
            "user_answer": (
                "Good software design focuses on modular structure and maintainable code."
            )
        },
        "no_rag": {
            "question": "Explain good software design.",
            "user_answer": (
                "Good design makes software easy to use."
            )
        }
    },
    {
        "subtopic": "project documentation",
        "rag": {
            "question": "What is the role of documentation in a software project?",
            "docs": [
                "Documentation supports knowledge transfer and long-term maintenance."
            ],
            "user_answer": (
                "Documentation helps developers understand and maintain the software."
            )
        },
        "no_rag": {
            "question": "Why is documentation needed in software projects?",
            "user_answer": (
                "Documentation is useful for projects."
            )
        }
    },
    {
        "subtopic": "software lifecycle approaches",
        "rag": {
            "question": "Compare different software lifecycle approaches.",
            "docs": [
                "Common lifecycle models include Waterfall, Agile, and Spiral.",
                "Each lifecycle model has different strengths and weaknesses."
            ],
            "user_answer": (
                "Software lifecycle approaches include models like Waterfall and Agile, "
                "which differ in flexibility and iteration."
            )
        },
        "no_rag": {
            "question": "Explain software lifecycle models.",
            "user_answer": (
                "Software lifecycle models describe how software is developed."
            )
        }
    }
]

# =========================
# SIDEBAR CONTROLS
# =========================
st.sidebar.header("LLM Evaluation Setup")

role = st.sidebar.text_input("Role", "Software Engineer")

use_hardcoded = st.sidebar.checkbox(
    "Use hardcoded subtopics (controlled evaluation)",
    value=True
)

n_questions = st.sidebar.number_input(
    "Number of Questions",
    min_value=1,
    max_value=5,
    value=5,
    disabled=use_hardcoded
)

run_eval = st.sidebar.button("▶ Run LLM Evaluation")

# =========================
# RUN EVALUATION
# =========================
debug_data = []

if run_eval:
    with st.spinner("Running LLM evaluation (RAG vs Non-RAG)..."):
        coord = EvaluationCoordinator(
            role=role,
            n_questions=len(HARDCODED_SUBTOPICS) if use_hardcoded else n_questions,
            use_hardcoded_subtopics=use_hardcoded,
            hardcoded_subtopics=HARDCODED_SUBTOPICS,
        )

        results = asyncio.run(coord.run())

        for r in results:
            debug_data.append({
                "subtopic": r["subtopic"],
                "docs": [
                    d.page_content if hasattr(d, "page_content") else str(d)
                    for d in (r["rag"]["docs"] or [])
                ],
                "rag_question": r["rag"]["question"],
                "no_rag_question": r["no_rag"]["question"],
            })

# =========================
# DISPLAY RESULTS
# =========================
if not debug_data:
    st.info("Klik **Run LLM Evaluation** untuk memulai evaluasi.")
else:
    for item in debug_data:
        st.header(f"📌 Subtopic: {item['subtopic']}")

        st.subheader("📄 Dokumen yang Diretrieve (RAG)")
        if item["docs"]:
            for i, doc in enumerate(item["docs"], 1):
                with st.expander(f"Document {i}", expanded=False):
                    st.write(doc)
        else:
            st.warning("Tidak ada dokumen yang diretrieve.")

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("🤖 Pertanyaan (RAG)")
            st.info(item["rag_question"])

        with col2:
            st.subheader("🤖 Pertanyaan (Non-RAG)")
            st.warning(item["no_rag_question"])

        st.divider()



st.set_page_config(
    page_title="Interview Chatbot Evaluation",
    layout="wide"
)

st.title("🧪 Interview Chatbot – RAG vs Non-RAG Evaluation")
st.caption("Fully hardcoded evaluation (subtopic, question, docs, user answer)")

st.divider()



# ============================================================
# AUTOMATED SCORING PANEL
# ============================================================
st.header("📊 Automated Answer Scoring")

st.info(
    "Semua pertanyaan dan jawaban di-hardcode untuk menghilangkan variansi user. "
    "Perbedaan skor sepenuhnya berasal dari grounding (RAG vs Non-RAG)."
)

# helper async runner
async def run_scoring(question, answer, answer_from_docs):
    return await score_answer(
        question=question,
        answer=answer,
        answer_from_docs=answer_from_docs,
        context=""
    )

# ============================================================
# SCORING LOOP
# ============================================================
for idx, item in enumerate(eval_data, start=1):
    st.divider()
    st.header(f"📌 Subtopic {idx}: {item['subtopic']}")

    for mode in ["rag", "no_rag"]:
        st.subheader(f"🧪 Mode: {mode.upper()}")

        question = item[mode]["question"]
        answer = item[mode]["user_answer"]
        docs = item[mode].get("docs", [])

        # ---- Display context ----
        st.markdown("**Question**")
        st.info(question)

        if mode == "rag":
            st.markdown("**Retrieved Documents (Ground Truth)**")
            for i, doc in enumerate(docs, 1):
                with st.expander(f"Document {i}"):
                    st.write(doc)

        st.markdown("**User Answer (Hardcoded)**")
        st.code(answer)

        answer_from_docs = "\n\n".join(docs) if mode == "rag" else ""

        # ---- Run scoring ----
        with st.spinner("Scoring with LLM evaluator..."):
            raw_score = asyncio.run(
                run_scoring(question, answer, answer_from_docs)
            )

        # ---- Parse output ----
        if isinstance(raw_score, dict):
            parsed = raw_score
        else:
            try:
                parsed = json.loads(raw_score)
            except Exception:
                parsed = {"raw_feedback": raw_score}

        # ---- Display results ----
        st.markdown("### 📊 Scoring Result")

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Score", parsed.get("score", 0))
            st.write("**Need Follow-up:**", parsed.get("need_followup", False))

        with col2:
            st.write("**Strengths**")
            st.success(parsed.get("strengths", "-"))

            st.write("**Weaknesses**")
            st.error(parsed.get("weaknesses", "-"))

        st.write("**Suggestions**")
        st.info(parsed.get("suggestions", "-"))

        st.markdown("**Raw Evaluator Output**")
        st.code(raw_score)


# ============================================================
# 🔁 REPEATED SCORING TEST (USING eval_data)
# ============================================================
st.divider()
st.header("🔁 Scoring Stability Test (5x – Same Question & Answer)")

st.info(
    "Scoring dijalankan 5 kali dengan input yang IDENTIK "
    "(question, answer, docs) untuk mengukur konsistensi evaluator."
)

N_RUNS = 5

# ============================================================
# 🔁 AUTO-RUN STABILITY TEST (5x, eval_data)
# ============================================================
st.divider()
st.header("🔁 Scoring Stability Test (Auto-Run, 5x)")

st.info(
    "Stability test dijalankan otomatis satu kali per session "
    "menggunakan input identik (question, answer, docs)."
)

N_RUNS = 5

# prevent rerun loop
if "stability_results" not in st.session_state:
    st.session_state.stability_results = []

    with st.spinner("Running stability test automatically..."):
        for idx, item in enumerate(eval_data, start=1):
            for mode in ["rag", "no_rag"]:

                question = item[mode]["question"]
                answer = item[mode]["user_answer"]
                docs = item[mode].get("docs", [])

                answer_from_docs = "\n\n".join(docs) if mode == "rag" else ""

                scores = []
                raw_outputs = []

                for _ in range(N_RUNS):
                    raw_score = asyncio.run(
                        run_scoring(
                            question,
                            answer,
                            answer_from_docs
                        )
                    )

                    if isinstance(raw_score, dict):
                        parsed = raw_score
                    else:
                        try:
                            parsed = json.loads(raw_score)
                        except Exception:
                            parsed = {"raw_feedback": raw_score}

                    scores.append(parsed.get("score", 0))
                    raw_outputs.append(parsed)

                avg_score = sum(scores) / len(scores)
                variance = sum(
                    (s - avg_score) ** 2 for s in scores
                ) / len(scores)

                st.session_state.stability_results.append({
                    "subtopic": item["subtopic"],
                    "mode": mode,
                    "scores": scores,
                    "avg": avg_score,
                    "variance": variance,
                    "raw_outputs": raw_outputs
                })

# ============================================================
# DISPLAY STABILITY RESULTS
# ============================================================
for res in st.session_state.stability_results:
    st.divider()
    st.header(f"📌 {res['subtopic']} — {res['mode'].upper()}")

    st.code(f"Scores: {res['scores']}")

    col1, col2, col3 = st.columns(3)
    col1.metric("Avg Score", round(res["avg"], 3))
    col2.metric("Variance", round(res["variance"], 6))
    col3.metric("Runs", N_RUNS)

    for i, out in enumerate(res["raw_outputs"], 1):
        with st.expander(f"Run {i} Output"):
            st.write(out)

