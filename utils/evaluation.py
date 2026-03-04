"""
judge.py
Windows-safe LLM-as-a-Judge
NO bitsandbytes
NO quantization
Paper-safe & stable
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import List, Optional


class LLMJudge:
    """
    Simple and stable LLM Judge for pairwise evaluation.
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-3B-Instruct",
        max_new_tokens: int = 16,
        device: Optional[str] = None,
    ):
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self._load_model()

    # ----------------------------
    # Load model
    # ----------------------------
    def _load_model(self):
        print(f"[INFO] Loading judge model: {self.model_name}")
        print(f"[INFO] Using device: {self.device}")

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True,
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            trust_remote_code=True,
        ).to(self.device)

        self.model.eval()

    # ----------------------------
    # Prompt
    # ----------------------------
    @staticmethod
    def build_prompt(
        question: str,
        answer_a: str,
        answer_b: str,
        criteria: Optional[List[str]] = None,
    ) -> str:
        if criteria is None:
            criteria = [
                "relevance",
                "clarity",
                "completeness",
                "factual correctness",
            ]

        criteria_text = "\n".join(f"- {c}" for c in criteria)

        return f"""
You are an expert evaluator.

Question:
{question}

Answer A:
{answer_a}

Answer B:
{answer_b}

Evaluate which answer is better.
Consider:
{criteria_text}

Respond with ONLY one word:
A
B
Tie
"""

    # ----------------------------
    # Judge
    # ----------------------------
    def judge(
        self,
        question: str,
        answer_a: str,
        answer_b: str,
        criteria: Optional[List[str]] = None,
    ) -> dict:
        prompt = self.build_prompt(
            question=question,
            answer_a=answer_a,
            answer_b=answer_b,
            criteria=criteria,
        )

        inputs = self.tokenizer(
            prompt, return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                temperature=0.0,
                do_sample=False,
            )

        decoded = self.tokenizer.decode(
            outputs[0], skip_special_tokens=True
        )

        verdict = decoded.strip().split()[-1]
        if verdict not in {"A", "B", "Tie"}:
            verdict = "Tie"

        return {
            "verdict": verdict,
            "raw_output": decoded,
        }


# ----------------------------
# Demo
# ----------------------------
if __name__ == "__main__":
    judge = LLMJudge()

    question = "How did you ensure data quality in your project?"

    rag_answer = (
        "I ensured data quality by validation rules, "
        "handling missing values, and automated audits."
    )

    non_rag_answer = (
        "I checked the data and fixed problems when I saw them."
    )

    result = judge.judge(
        question=question,
        answer_a=rag_answer,
        answer_b=non_rag_answer,
    )

    print("\n=== JUDGE RESULT ===")
    print(result)
