import streamlit as st
import asyncio
from llm_evaluation.coordinator_evaluation import EvaluationCoordinator
from agent.interviewer import score_answer


# ============================================================
# 🔴 FULL HARDCODED EVALUATION DATA (SINGLE SOURCE OF TRUTH)
# ============================================================
# Semua dikontrol → tidak ada variansi user

eval_data = [
  {
    "subtopic": "program complexity measurement",
    "rag": {
      "question": "What methods have you found to be effective in measuring the complexity of software using metrics such as Lines of Code (LOC), Cyclomatic Complexity, Class Coupling, and Depth of Inheritance?",
      "docs": [
        "Q: How to Measure the Complexity of Software? A: The complexity of software can be measured using several metrics that evaluate its structure and maintainability. Common approaches include Lines of Code (LOC), which counts the total number of executable lines; Cyclomatic Complexity, which measures the number of independent paths through the code; Class Coupling, which assesses dependencies between classes; and Depth of Inheritance, which measures how deep a class hierarchy is. These metrics help assess code quality and predict potential maintenance challenges.",
        "Q: What is the time complexity of binary search? A: The time complexity of binary search is O(log n) because the search space is halved with each comparison.",
        "Q: What is a Function Point? A: A function point is a metric used to measure the functionality of software from the user’s perspective. It quantifies the amount of business functionality the software provides by evaluating inputs, outputs, user interactions, files, and external interfaces. Function points are widely used in software estimation because they provide a technology-independent measure of software size and complexity."
      ],
      "user_answer": "Program complexity can be determined mainly by how fast the software executes and how much memory it consumes. Programs that run quickly and use minimal memory are considered less complex, while algorithms such as binary search are highly complex because they rely on advanced logic and recursion."
    },
    "no_rag": {
      "question": "What methods have you found to be effective in measuring the complexity of software using metrics such as Lines of Code (LOC), Cyclomatic Complexity, Class Coupling, and Depth of Inheritance?",
      "user_answer": "Program complexity can be determined mainly by how fast the software executes and how much memory it consumes. Programs that run quickly and use minimal memory are considered less complex, while algorithms such as binary search are highly complex because they rely on advanced logic and recursion."
    }
  },
  {
    "subtopic": "quality management",
    "rag": {
      "question": "How does a software development team effectively implement configuration management to ensure quality and traceability throughout the entire lifecycle of their projects?",
      "docs": [
        "Q: What is cost of quality? A: Cost of quality quantifies the total effort spent on ensuring and maintaining quality within a project. It includes prevention costs to avoid defects, appraisal costs for inspections and testing, and correction costs for rework and defect resolution.",
        "Q: What is software quality? A: Software quality refers to the degree to which a system, component, or process meets specified requirements and fulfills user or customer expectations. It emphasizes controlling software engineering processes and methods to ensure quality across multiple dimensions such as reliability, functionality, and usability.",
        "Q: What is Configuration Management? A: Configuration management is the process of systematically handling changes in a software system to maintain its integrity and traceability throughout the life cycle. It includes activities such as version control, change management, and build management. The goal is to ensure that all changes are made systematically, all versions are tracked, and the software can be reproduced and maintained accurately."
      ],
      "user_answer": "A software development team effectively implements configuration management by systematically handling changes throughout the software lifecycle to preserve integrity and traceability. This includes using version control to track and reproduce different software states, enforcing formal change management to ensure modifications are reviewed and approved, and applying build management so the system can be consistently assembled and maintained. These practices ensure that all changes are traceable and auditable, directly supporting software quality by keeping the system aligned with specified requirements and user expectations, while also reducing defect-related rework costs through controlled and documented updates."
    },
    "no_rag": {
      "question": "How does a software development team effectively implement configuration management to ensure quality and traceability throughout the entire lifecycle of their projects?",
      "user_answer": "A software development team effectively implements configuration management by systematically handling changes throughout the software lifecycle to preserve integrity and traceability. This includes using version control to track and reproduce different software states, enforcing formal change management to ensure modifications are reviewed and approved, and applying build management so the system can be consistently assembled and maintained. These practices ensure that all changes are traceable and auditable, directly supporting software quality by keeping the system aligned with specified requirements and user expectations, while also reducing defect-related rework costs through controlled and documented updates."
    }
  },
  {
    "subtopic": "good software design",
    "rag": {
      "question": "What specific strategies would you employ to ensure that a software design is both modular and maintainable, thus facilitating scalability and efficient performance?",
      "docs": [
        "Q: What are the characteristic of good software design? A: A good software design is correct, understandable, efficient, and maintainable. It accurately implements requirements, is easy to comprehend, performs optimally, and allows for future modifications with minimal effort.",
        "Q: What are some key considerations when designing scalable and maintainable software systems? A: Key considerations include modular design, choosing efficient data structures and algorithms, and implementing proper error handling and logging. Modularity allows independent development and scaling, while optimized algorithms ensure performance under increased loads. Good logging aids in troubleshooting, and clear documentation supports maintainability. Balancing these elements results in robust, scalable, and easily extendable software systems.",
        "Q: What is the difference between top model and bottom model design? A: The top-down design approach begins with a broad system overview and breaks it down into smaller components, while the bottom-up approach starts from basic modules and integrates them into higher-level systems. Both approaches aim to achieve well-structured software architecture."
      ],
      "user_answer": "Modular and maintainable software design can be achieved by selecting a popular design pattern and writing detailed comments. Performance issues can usually be resolved later by upgrading hardware, so design decisions do not strongly affect scalability or maintainability."
    },
    "no_rag": {
      "question": "What specific strategies would you employ to ensure that a software design is both modular and maintainable, thus facilitating scalability and efficient performance?",
      "user_answer": "Modular and maintainable software design can be achieved by selecting a popular design pattern and writing detailed comments. Performance issues can usually be resolved later by upgrading hardware, so design decisions do not strongly affect scalability or maintainability."
    }
  },
  {
    "subtopic": "project documentation",
    "rag": {
      "question": "What role does the Software Requirement Specification (SRS) document play in the overall project documentation for a software development project?",
      "docs": [
        "Q: What is software project management? A: Software project management is the discipline of planning, organizing, leading, and controlling software projects.",
        "Q: What are Software Project Estimation Techniques? A: Software project estimation techniques are methods used to predict the time, cost, effort, and resources required to complete a software project.",
        "Q: Why is SRS document needed? A: The Software Requirement Specification (SRS) document formally describes what the system should do from the user’s perspective."
      ],
      "user_answer": "The SRS document defines what the system should do and acts as a reference for developers and stakeholders throughout the project."
    },
    "no_rag": {
      "question": "What role does the Software Requirement Specification (SRS) document play in the overall project documentation for a software development project?",
      "user_answer": "The SRS document defines what the system should do and acts as a reference for developers and stakeholders throughout the project."
    }
  },
  {
    "subtopic": "software lifecycle approaches",
    "rag": {
      "question": "What can you explain about the differences and similarities between Agile methodology and DevOps in terms of their roles within a software lifecycle approach?",
      "docs": [
        "Q: What is Agile methodology? A: Agile is an iterative and incremental approach to software development.",
        "Q: What is DevOps? A: DevOps is a set of practices combining software development and IT operations.",
        "Q: What are the advantages and disadvantages of linear-sequential life cycle model?"
      ],
      "user_answer": "Agile and DevOps both focus on delivering software efficiently. Agile improves development speed through iterations, while DevOps supports this by automating deployment."
    },
    "no_rag": {
      "question": "What can you explain about the differences and similarities between Agile methodology and DevOps in terms of their roles within a software lifecycle approach?",
      "user_answer": "Agile and DevOps both focus on delivering software efficiently. Agile improves development speed through iterations, while DevOps supports this by automating deployment."
    }
  }
]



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
    "program complexity measurement",
    "quality management",
    "good software design",
    "project documentation",
    "software lifecycle approaches",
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

st.sidebar.markdown("**Hardcoded Subtopics:**")
for s in HARDCODED_SUBTOPICS:
    st.sidebar.write(f"• {s}")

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

        # 🔒 HARD ISOLATION — NO DOC LEAK POSSIBLE
        if mode == "rag":
            raw_docs = item["rag"].get("docs", [])
        else:
            raw_docs = []

        docs = [
            doc.split("A:", 1)[1].strip()
            for doc in raw_docs
            if "A:" in doc
        ]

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

        # 🔒 TRUE NO-RAG: docs are NULL, not empty string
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

# =========================
# RUN STABILITY TEST
# =========================
if st.button("▶ Run Stability Test (5x)"):
    with st.spinner("Running repeated scoring for all eval_data..."):

        for idx, item in enumerate(eval_data, start=1):
            st.divider()
            st.header(f"📌 Subtopic {idx}: {item['subtopic']}")

            for mode in ["rag", "no_rag"]:
                st.subheader(f"🧪 Mode: {mode.upper()}")

                question = item[mode]["question"]
                answer = item[mode]["user_answer"]
                docs = item[mode].get("docs", [])

                answer_from_docs = "\n\n".join(docs) if mode == "rag" else ""

                st.markdown("**Question**")
                st.info(question)

                st.markdown("**Answer (Hardcoded)**")
                st.code(answer)

                if mode == "rag":
                    st.markdown("**Docs (Grounding)**")
                    for i, doc in enumerate(docs, 1):
                        with st.expander(f"Document {i}"):
                            st.write(doc)

                # -------------------------
                # Run scoring N times
                # -------------------------
                scores = []
                raw_outputs = []

                for run_id in range(1, N_RUNS + 1):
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

                # -------------------------
                # Display results
                # -------------------------
                st.markdown("### 📊 Repeated Scoring Results")

                for i, res in enumerate(raw_outputs, 1):
                    with st.expander(f"Run {i}"):
                        st.write(res)

                # -------------------------
                # Statistics
                # -------------------------
                avg_score = sum(scores) / len(scores)
                min_score = min(scores)
                max_score = max(scores)
                variance = sum((s - avg_score) ** 2 for s in scores) / len(scores)

                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Avg Score", round(avg_score, 3))
                col2.metric("Min Score", min_score)
                col3.metric("Max Score", max_score)
                col4.metric("Variance", round(variance, 6))

                st.code(f"Scores: {scores}")
