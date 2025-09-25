# utils/llm_provider.py
import os
from langchain.chat_models import ChatOpenAI
try:
    from langchain.chat_models import ChatOllama
    OLLAMA_AVAILABLE = True
except Exception:
    OLLAMA_AVAILABLE = False

from dotenv import load_dotenv
load_dotenv()

USE_OLLAMA = os.getenv("USE_OLLAMA", "false").lower() in ("1","true","yes")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "mistral")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

def get_chat_model(temperature=0.2):
    if USE_OLLAMA and OLLAMA_AVAILABLE:
        return ChatOllama(model=OLLAMA_MODEL, temperature=temperature)
    if not OPENAI_API_KEY:
        raise RuntimeError("No OPENAI_API_KEY set and Ollama not available. Set one or install/enable Ollama.")
    return ChatOpenAI(openai_api_key=OPENAI_API_KEY, temperature=temperature)
