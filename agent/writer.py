import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)

from utils.llm_provider import get_chat_model
from langchain_core.messages import HumanMessage
from researcher import research_subtopic

async def write_section(subtopic: str, docs=None):
    if docs is None:
        docs = research_subtopic(subtopic)

    llm = get_chat_model()
    context = "\n".join([d.page_content for d in docs])
    prompt = f"Write an interview training note about {subtopic} using this context:\n{context}"
    resp = await llm.ainvoke([HumanMessage(content=prompt)])
    return resp.content
