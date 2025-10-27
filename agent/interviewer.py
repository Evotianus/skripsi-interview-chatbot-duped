import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)

from utils.llm_provider import get_chat_model
from agent.researcher import research_subtopic
from langchain_core.messages import HumanMessage
import json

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
