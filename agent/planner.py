# planner.py
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)

from utils.llm_provider import get_chat_model
from langchain_core.messages import HumanMessage

async def plan_from_topic(topic: str, n_subtopics=3):
    llm = get_chat_model()
    prompt = f"Generate {n_subtopics} interview subtopics for the role: {topic}. Return as a list."
    resp = await llm.ainvoke([HumanMessage(content=prompt)])
    return [line.strip("-• ") for line in resp.content.split("\n") if line.strip()]
