import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import json
import asyncio
from agent.interviewer import next_question, score_answer
from agent.planner import plan_from_topic
from agent.researcher import research_subtopic


class Coordinator:
    def __init__(self, role: str, level: str, n_questions: int):
        self.role = role
        self.level = level
        self.n_questions = n_questions

        # conversation state
        self.conv = []  # list of turns: {"q", "a", "is_followup", "parent_idx", "feedback"}
        self.done = False
        self.current_q = None  # index into self.conv
        self.followup_counts = {}  # map parent_idx -> number of followups created
        self.subtopics = []  # list of planned subtopics
        self.docs = None  # docs returned by research_subtopic for current main question

        # debug toggle
        self.debug = True

    # -----------------------------
    # Debug helper
    # -----------------------------
    def dprint(self, *args, **kwargs):
        if self.debug:
            print(*args, **kwargs)

    # -----------------------------
    # Feedback parsing helpers
    # -----------------------------
    def parse_feedback(self, raw_output) -> dict:
        """
        Parse the raw output from the LLM scoring function into a normalized dict.
        Accepts dicts (already-parsed), JSON strings, or plain text.
        """
        parsed = {}
        if isinstance(raw_output, dict):
            parsed = raw_output.copy()
        elif isinstance(raw_output, str):
            try:
                parsed = json.loads(raw_output)
            except json.JSONDecodeError:
                # If plain text, wrap it
                parsed = {"raw_feedback": raw_output}

        # coerce values safely
        score = parsed.get("score", 0)
        try:
            score = int(score)
        except Exception:
            # in case score is non-numeric
            score = 0

        need_followup = parsed.get("need_followup", False)
        # Coerce boolean carefully
        if isinstance(need_followup, str):
            need_followup = need_followup.lower() in ("true", "1", "yes")

        return {
            "score": score,
            "strengths": parsed.get("strengths", ""),
            "weaknesses": parsed.get("weaknesses", ""),
            "suggestions": parsed.get("suggestions", parsed.get("suggestions_for_improvement", "")),
            "need_followup": bool(need_followup),
            "followup_question": parsed.get("followup_question", ""),
            "followup_reason": parsed.get("followup_reason", ""),
            "raw_feedback": parsed.get("raw_feedback", parsed if isinstance(raw_output, str) else raw_output),
        }

    # -----------------------------
    # Flow control
    # -----------------------------
    async def start_interview(self):
        """
        Initialize conversation and generate subtopics via planner.
        Add first intro question as the first main question.
        """
        self.conv = []
        self.done = False
        self.followup_counts = {}

        # Generate subtopics
        self.subtopics = await plan_from_topic(self.role, self.n_questions)
        self.dprint(f"[Planner] Subtopics for role '{self.role}': {self.subtopics}")

        # First question (introduction)
        intro_q = (
            f"Halo! Mari kita mulai dengan perkenalan singkat. "
            f"Bisakah Anda menceritakan tentang diri Anda dan latar belakang Anda di bidang ?"
        )
        # parent_idx None indicates main question (not a follow-up)
        self.conv.append({"q": intro_q, "a": None, "is_followup": False, "parent_idx": None})
        self.current_q = 0
        self.dprint(f"[Start] First question added (is_followup=False): {intro_q}")

    async def next_main_question(self):
        """
        Move to the next main question based on how many main (non-followup) questions have been answered.
        """
        # Only count main questions (parent_idx is None) that have answers
        main_qs_answered = [t for t in self.conv if t.get("a") is not None and t.get("parent_idx") is None]

        if len(main_qs_answered) >= self.n_questions:
            # Finish interview
            self.done = True
            self.current_q = None
            self.conv.append({
                "q": "Thank you for your time! That concludes our interview.",
                "a": None,
                "is_followup": False,
                "parent_idx": None
            })
            self.dprint("[End] Interview completed.")
            return

        # Determine next subtopic index safely
        next_idx = len(main_qs_answered)
        if next_idx >= len(self.subtopics):
            # Defensive: if subtopics shorter than expected, ask planner for fallback or reuse last
            self.dprint(f"[WARN] Not enough subtopics (requested index {next_idx}). Using last available or empty subtopic.")
            subtopic = self.subtopics[-1] if self.subtopics else ""
        else:
            subtopic = self.subtopics[next_idx]

        self.dprint(f"[DEBUG] Next subtopic: '{subtopic}' (index {next_idx})")

        # Retrieve docs for the subtopic (synchronous call in your pipeline)
        try:
            self.docs = research_subtopic(subtopic) if subtopic else None
        except Exception as e:
            self.dprint(f"[ERROR] research_subtopic failed: {e}")
            self.docs = None

        if not self.docs:
            self.dprint(f"[WARN] No docs found for subtopic '{subtopic}'")

        # Ask next main question using the planner/interviewer
        q = await next_question("", self.role, self.level, subtopic=subtopic, docs_as_param=self.docs)
        self.conv.append({"q": q, "a": None, "is_followup": False, "parent_idx": None})
        self.current_q = len(self.conv) - 1
        self.dprint(f"[Next Q] New main question (is_followup=False): {q}")

    async def answer_question(self, answer: str, followup_enabled=True, max_followups_per_question=1):
        """
        Process an answer to the current question.
        Option B: allow multiple follow-ups per main question up to max_followups_per_question.
        """
        # sanity check
        if self.current_q is None:
            self.dprint("[ERROR] current_q is None – no active question to answer.")
            return

        cur_idx = self.current_q
        cur_turn = self.conv[cur_idx]
        cur_turn["a"] = answer

        self.dprint(f"[Answer] Received for Q{cur_idx}: {cur_turn['q']}")
        self.dprint(f"[Answer] is_followup={cur_turn.get('is_followup')} | Answer={answer}")

        # Build context only for follow-up scoring if needed
        context = ""
        if cur_turn.get("is_followup"):
            context = "\n".join([f"Q: {t['q']}\nA: {t['a']}" for t in self.conv if t.get("a")])

        # Decide whether to include docs: skip only for very first intro question
        if self.current_q == 0 or not self.docs:
            answer_from_docs = ""
            self.dprint("\n[Docs Skipped] First question or no docs.\n")
        else:
            answer_from_docs = "\n\n".join(d.metadata.get("answer", "") for d in self.docs)
            self.dprint("\n--- Combined Answers From Docs ---")
            self.dprint(answer_from_docs if answer_from_docs else "[NO ANSWERS FOUND]")
            self.dprint("\n=== END COMBINED ANSWERS ===\n")

        # Score the answer (await directly)
        # choose correct signature: your score_answer may accept answer_from_docs and context
        try:
            score_res = await score_answer(question=cur_turn["q"], answer=answer, answer_from_docs=answer_from_docs, context=context)
        except TypeError:
            # fallback if older signature doesn't accept answer_from_docs
            score_res = await score_answer(question=cur_turn["q"], answer=answer, context=context)

        res = self.parse_feedback(score_res)

        # store feedback
        cur_turn["feedback"] = res
        self.dprint(f"[Feedback] Parsed: need_followup={res.get('need_followup')} | score={res.get('score')}")

        # -----------------------------
        # Follow-up logic (Option B: multiple follow-ups per main question)
        # -----------------------------
        # Only allow follow-ups for main questions (parent_idx is None) or follow-ups created from a main question,
        # but we should not create follow-ups for the thank-you final message.
        parent_idx = cur_turn.get("parent_idx")
        is_main_question = parent_idx is None

        # If the current turn is a follow-up, its parent_idx points to the main question index.
        # To track followups per main question, use `parent_idx` (for main question itself it's cur_idx).
        main_parent_idx = parent_idx if parent_idx is not None else cur_idx

        # initialize count if needed
        self.followup_counts.setdefault(main_parent_idx, 0)

        # If scoring requires follow-up and we haven't exceeded the per-main limit, create another follow-up
        if followup_enabled and res.get("need_followup"):
            cnt = self.followup_counts.get(main_parent_idx, 0)

            if cnt < max_followups_per_question:
                # Prefer the model-provided followup question; fallback to a templated prompt
                fq = res.get("followup_question") or f"Could you elaborate on: '{answer}'?"

                # create a follow-up turn whose parent_idx points to the main question index
                new_turn = {"q": fq, "a": None, "is_followup": True, "parent_idx": main_parent_idx}

                # insert directly after current turn (so user answers follow-up next)
                self.conv.insert(cur_idx + 1, new_turn)

                # increment count for that main question
                self.followup_counts[main_parent_idx] = cnt + 1

                # move current pointer to the new follow-up
                self.current_q = cur_idx + 1

                self.dprint(f"[Follow-up Triggered] main_parent_idx={main_parent_idx} cnt={cnt+1}")
                self.dprint(f"[Follow-up Reason] {res.get('followup_reason')}")
                self.dprint(f"[Follow-up Question] {fq}")

                return  # wait for user to answer the follow-up
            else:
                self.dprint(f"[Follow-ups Exhausted] main_parent_idx={main_parent_idx} count={cnt}")
        else:
            self.dprint("[Follow-up] Not needed or disabled.")

        # -----------------------------
        # No follow-up created (either not needed or limit reached) -> move to next main question
        # -----------------------------
        await self.next_main_question()
