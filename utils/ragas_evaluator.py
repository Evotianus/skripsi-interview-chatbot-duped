# ============================
# 1. Imports
# ============================
from langchain_ollama import ChatOllama
from ragas.embeddings import HuggingFaceEmbeddings
import openai
from ragas import EvaluationDataset, evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import LLMContextRecall, Faithfulness, FactualCorrectness
import numpy as np


# ============================
# 2. Initialize Models
# ============================
llm = ChatOllama(model="mistral", temperature=0.2)
embeddings = HuggingFaceEmbeddings(model = "sentence-transformers/all-MiniLM-L6-v2")


# ============================
# 3. Minimal RAG Class
# ============================
class RAG:
    def __init__(self):
        self.documents = []
        self.vectors = None

    def load_documents(self, docs):
        self.documents = docs
        self.vectors = embeddings.embed_texts(docs)

    def get_most_relevant_docs(self, query, top_k=1):
        query_vec = embeddings.embed_text(query)
        scores = [np.dot(query_vec, v) for v in self.vectors]
        top_ids = np.argsort(scores)[-top_k:][::-1]
        return [self.documents[i] for i in top_ids]

    def generate_answer(self, query, contexts):
        prompt = f"Context: {contexts}\n\nQuestion: {query}\nAnswer:"
        result = llm.invoke(prompt)
        return result.content


# ============================
# 4. Load Documents
# ============================
sample_docs = [
    "Albert Einstein proposed the theory of relativity, which transformed our understanding of time, space, and gravity.",
    # "Marie Curie was a physicist and chemist who conducted pioneering research on radioactivity and won two Nobel Prizes.",
    # "Isaac Newton formulated the laws of motion and universal gravitation, laying the foundation for classical mechanics.",
    # "Charles Darwin introduced the theory of evolution by natural selection in his book 'On the Origin of Species'.",
    # "Ada Lovelace is regarded as the first computer programmer for her work on Charles Babbage's early mechanical computer, the Analytical Engine."
]

rag = RAG()
rag.load_documents(sample_docs)


# ============================
# 5. Build Evaluation Dataset
# ============================
sample_queries = [
    "Who introduced the theory of relativity?",
    # "Who was the first computer programmer?",
    # "What did Isaac Newton contribute to science?",
    # "Who won two Nobel Prizes for research on radioactivity?",
    # "What is the theory of evolution by natural selection?"
]

expected_responses = [
    sample_docs[0],
    # sample_docs[4],
    # sample_docs[2],
    # sample_docs[1],
    # sample_docs[3],
]

dataset = []
for query, reference in zip(sample_queries, expected_responses):
    retrieved = rag.get_most_relevant_docs(query)
    answer = rag.generate_answer(query, retrieved)

    dataset.append({
        "user_input": query,
        "retrieved_contexts": retrieved,
        "response": answer,
        "reference": reference
    })

evaluation_dataset = EvaluationDataset.from_list(dataset)


# ============================
# 6. Evaluate Using RAGAS
# ============================
evaluator_llm = LangchainLLMWrapper(llm)

result = evaluate(
    dataset=evaluation_dataset,
    metrics=[LLMContextRecall(), Faithfulness(), FactualCorrectness()],
    llm=evaluator_llm
)

print(result)
