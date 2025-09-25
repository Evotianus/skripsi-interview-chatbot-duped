# Interview Agent: AI-driven Adaptive Interview System

This project implements an **AI-powered interview agent** capable of dynamically generating interview questions, evaluating answers, and producing structured feedback. It leverages **multi-view embeddings**, **LLM reasoning**, and **retrieval-based evaluation** to simulate a human-like interview process.

---

## Pipeline Overview

1. **Planner**  
   - Generates interview **subtopics** based on role and level.
   - Guides the structure of the interview.

2. **Researcher**  
   - Retrieves **knowledge documents** from the KnowledgeBase vectorstore.
   - Provides context for question generation and note creation.

3. **Interviewer / Coordinator**  
   - Orchestrates the interview flow: main questions, follow-ups, and scoring.
   - Parses LLM output into structured JSON with `score`, `strengths`, `weaknesses`, `suggestions`, and `need_followup`.
   - Uses **AnswerBank FAISS** as a secondary reference for evaluating candidate answers.

4. **Writer (Training Notes)**  
   - Generates structured notes from retrieved documents for each subtopic.
   - Optionally integrates evaluation feedback for content refinement.

---

## Key Features / Novelties

- **Multi-view Embeddings**  
  Combines **semantic embeddings (Ollama)** with **technical/code embeddings (CodeBERT)** for richer representation of Q+A pairs.

- **Dual Q+A Representation**  
  Embeds question and answer together, preserving context for similarity search and evaluation.

- **Adaptive Interview Flow**  
  Generates follow-up questions automatically when answers are ambiguous or incomplete.

- **Hybrid Evaluation**  
  Candidate answers are assessed using both **LLM scoring** and **retrieval-based similarity** against an AnswerBank.

- **Modular and Extensible**  
  Planner → Researcher → Interviewer pipeline allows flexible integration of new models or vectorstores.

- **Dual FAISS Vectorstores**  
  - KnowledgeBase: Supports planning and context retrieval.  
  - AnswerBank: Supports answer evaluation and grading.

---

Dokumentasi menjalankan code: 
1. Jalankan di cmd "pip install -r .\requirements.txt"
2. Download ollama (di website), lalu di cmd bebas cmd mana aja "ollama pull mistral"
3. Jalankan code di scripts menggunakan cmd "python -m .\scripts\{nama_script}" berurutan dari a-g
4. Kemudian run streamlit menggunakan "python -m streamlit run app\streamlit_app.py"