import json
from pathlib import Path
from utils.llm_provider import get_chat_model
from langchain.schema import HumanMessage   # <-- ADD THIS

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "synthetic" / "synthetic.jsonl"
OUT.parent.mkdir(parents=True, exist_ok=True)

roles = ["Software Engineer", "Data Scientist", "Product Manager"]
levels = ["Junior", "Mid", "Senior"]

llm = get_chat_model(temperature=0.3)

template = (
    "You are a professional interviewer. For the role '{role}' at level '{level}', generate 5 adaptive interview items. "
    "For each item return JSON with keys: question, ideal_answer (short), difficulty (1-5), feedback_points (list of 2-3)."
)

out = []
for role in roles:
    for level in levels:
        prompt = template.format(role=role, level=level)
        resp = llm([HumanMessage(content=prompt)])   # <-- FIXED
        text = resp.content
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                items = parsed
            else:
                items = [parsed]
        except Exception:
            items = [{"raw": text}]
        for it in items:
            entry = {"role": role, "level": level}
            entry.update(it)
            out.append(entry)

with open(OUT, "w", encoding="utf-8") as f:
    for item in out:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

print("Saved synthetic items:", len(out))
