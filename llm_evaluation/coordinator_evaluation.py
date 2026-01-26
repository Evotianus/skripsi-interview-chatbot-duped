from agent.planner import plan_from_topic
from agent.researcher import research_subtopic
from agent.interviewer import next_question


class EvaluationCoordinator:
    """
    Coordinator untuk evaluasi RAG vs Non-RAG
    Level kandidat DIKUNCI ke: "General"
    """

    def __init__(
        self,
        role: str,
        n_questions: int = 5,
        use_hardcoded_subtopics: bool = False,
        hardcoded_subtopics: list[str] | None = None,
    ):
        self.role = role
        self.level = "General"   # 🔒 HARD-CODED LEVEL
        self.n_questions = n_questions

        self.use_hardcoded_subtopics = use_hardcoded_subtopics
        self.hardcoded_subtopics = hardcoded_subtopics or []

        self.results = []
        self.debug = True

    def dprint(self, *args):
        if self.debug:
            print(*args)

    async def run(self):
        self.results = []

        # -----------------------------
        # Subtopic selection
        # -----------------------------
        if self.use_hardcoded_subtopics:
            subtopics = self.hardcoded_subtopics[: self.n_questions]
            self.dprint("[Eval] Using HARDCODED subtopics:")
        else:
            subtopics = await plan_from_topic(self.role, self.n_questions)
            self.dprint("[Eval] Using PLANNER-generated subtopics:")

        self.dprint(subtopics)

        # -----------------------------
        # Generate questions
        # -----------------------------
        for idx, subtopic in enumerate(subtopics):
            self.dprint(f"\n[Eval] Subtopic {idx + 1}: {subtopic}")

            # ---------- RAG ----------
            try:
                docs = research_subtopic(subtopic)
            except Exception as e:
                self.dprint(f"[ERROR] research_subtopic failed: {e}")
                docs = None

            rag_question = await next_question(
                "",
                self.role,
                self.level,          # ✅ ALWAYS "General"
                subtopic=subtopic,
                docs_as_param=docs,
            )

            # ---------- NON-RAG ----------
            no_rag_question = await next_question(
                "",
                self.role,
                self.level,          # ✅ ALWAYS "General"
                subtopic=subtopic,
                docs_as_param=None,
            )

            self.results.append({
                "subtopic": subtopic,
                "rag": {
                    "docs": docs,
                    "question": rag_question,
                },
                "no_rag": {
                    "question": no_rag_question,
                }
            })

        return self.results
