import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import json
import asyncio
from agent.interviewer import next_question, score_answer, assess_and_followup
from agent.planner import plan_from_topic  # <-- NEW

class Coordinator:
    def __init__(self, role: str, level: str, n_questions: int):
        self.role = role
        self.level = level
        self.n_questions = n_questions
        self.conv = []  # {q, a, is_followup, parent_idx, feedback}
        self.done = False
        self.current_q = None
        self.followup_counts = {}
        self.subtopics = []  # <-- NEW

    # -----------------------------
    # Feedback parsing helpers
    # -----------------------------
    def parse_feedback(self, raw_output) -> dict:
        parsed = {}
        text = ""

        if isinstance(raw_output, dict):
            parsed = raw_output.copy()
            text = raw_output.get("llm_feedback", "")
        elif isinstance(raw_output, str):
            text = raw_output
            try:
                parsed = json.loads(raw_output)
            except json.JSONDecodeError:
                parsed = {}

        score = parsed.get("score") or 0
        return {
            "score": int(score),
            "strengths": parsed.get("strengths", ""),
            "weaknesses": parsed.get("weaknesses", ""),
            "suggestions": parsed.get("suggestions", parsed.get("suggestions_for_improvement", "")),
            "need_followup": bool(parsed.get("need_followup", False)),
            "followup_question": parsed.get("followup_question", ""),
            "followup_reason": parsed.get("followup_reason", ""),
            "raw_feedback": raw_output,
        }

    # -----------------------------
    # Flow control
    # -----------------------------
    async def start_interview(self):
        self.conv = []
        self.done = False
        self.followup_counts = {}

        # -----------------------------
        # Step 1: Generate subtopics
        # -----------------------------
        self.subtopics = await plan_from_topic(self.role, self.n_questions)
        # 👀 Monitoring: print to console
        print(f"[Planner] Subtopics for role '{self.role}': {self.subtopics}")

        # -----------------------------
        # Step 2: First question: introduction
        # -----------------------------
        intro_q = (
            f"Hello! Let's start with a brief introduction. "
            f"Can you tell me about yourself and your background in {self.role}?"
        )
        self.conv.append({"q": intro_q, "a": None, "is_followup": False, "parent_idx": None})
        self.current_q = 0
        print(f"[Start] First question added (is_followup=False): {intro_q}")

    async def next_main_question(self):
        main_qs = [t for t in self.conv if not t.get("is_followup") and t.get("a") is not None]

        if len(main_qs) >= self.n_questions:
            self.done = True
            self.current_q = None
            # Thank-you message at the end
            self.conv.append({
                "q": "Thank you for your time! That concludes our interview.",
                "a": None,
                "is_followup": False,
                "parent_idx": None
            })
            print("[End] Interview completed.")
            return

        # -----------------------------
        # Use subtopics for next question
        # -----------------------------
        subtopic = self.subtopics[len(main_qs)]  # pick next subtopic
        print(f"[DEBUG] Next subtopic: '{subtopic}' (index {len(main_qs)})")
        q = await next_question("", self.role, self.level, subtopic=subtopic)
        self.conv.append({"q": q, "a": None, "is_followup": False, "parent_idx": None})
        self.current_q = len(self.conv) - 1
        print(f"[Next Q] New main question (is_followup=False): {q}")

    async def answer_question(self, answer: str, followup_enabled=True, max_followups_per_question=1):
        cur_idx = self.current_q
        cur_turn = self.conv[cur_idx]
        cur_turn["a"] = answer

        print(f"[Answer] Received for Q{cur_idx}: {cur_turn['q']}")
        print(f"[Answer] is_followup={cur_turn.get('is_followup')} | Answer={answer}")

        # -----------------------------
        # Context only for follow-ups
        # -----------------------------
        context = ""
        if cur_turn.get("is_followup"):
            context = "\n".join([f"Q: {t['q']}\nA: {t['a']}" for t in self.conv if t.get("a")])

        # -----------------------------
        # Score and follow-up
        # -----------------------------
        if followup_enabled and not cur_turn.get("is_followup"):
            score_task = score_answer(cur_turn["q"], answer)
            followup_task = assess_and_followup(cur_turn["q"], answer, context)
            score_res, followup_res = await asyncio.gather(score_task, followup_task)

            res = self.parse_feedback({
                **(score_res if isinstance(score_res, dict) else {}),
                **(followup_res if isinstance(followup_res, dict) else {}),
            })
        else:
            score_res = await score_answer(cur_turn["q"], answer, context)
            res = self.parse_feedback(score_res if isinstance(score_res, dict) else {"score": score_res})

        cur_turn["feedback"] = res
        print(f"[Feedback] Parsed: need_followup={res.get('need_followup')} | score={res.get('score')}")

        # -----------------------------
        # Add follow-up if needed
        # -----------------------------
        if followup_enabled and res.get("need_followup") and not cur_turn.get("is_followup"):
            parent_idx = cur_idx
            cnt = self.followup_counts.get(parent_idx, 0)
            if cnt < max_followups_per_question:
                fq = res.get("followup_question") or f"Could you elaborate more on your previous answer: '{answer}'?"

                # 👀 Monitoring logs
                print(f"[Follow-up Triggered] need_followup={res.get('need_followup')}")
                print(f"[Follow-up Reason] {res.get('followup_reason')}")
                print(f"[Follow-up Question] {fq}")

                new_turn = {"q": fq, "a": None, "is_followup": True, "parent_idx": parent_idx}
                self.conv.insert(cur_idx + 1, new_turn)
                self.followup_counts[parent_idx] = cnt + 1
                self.current_q = cur_idx + 1
                return
        else:
            print("[Follow-up] Not needed or skipped.")

        # -----------------------------
        # Move to next unanswered
        # -----------------------------
        next_unanswered = next((i for i, t in enumerate(self.conv) if t.get("a") is None), None)
        if next_unanswered is not None:
            self.current_q = next_unanswered
            print(f"[Next] Moving to unanswered question at index {next_unanswered}")
        else:
            print("[Next] No unanswered left, fetching next main question...")
            await self.next_main_question()
