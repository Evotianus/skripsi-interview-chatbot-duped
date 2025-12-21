Free Local Evaluation
=====================

You can evaluate model outputs locally without using paid APIs. A simple evaluator is provided at `scripts/evaluate_model_free.py`.

Input format (JSONL): each line should be a JSON object containing at least `response` and `reference` fields. Example:

```
{"user_input": "What is relativity?", "response": "Einstein's theory...", "reference": "Albert Einstein proposed the theory of relativity..."}
```

Run the evaluator locally:

```bash
python3 scripts/evaluate_model_free.py --predictions data/processed/test.jsonl --out results/eval_augmented.jsonl
```

This produces a short summary printed to stdout with the following metrics:
- BLEU-1..4 (n-gram precision and a BLEU-like combined score)
- ROUGE-L (average F1 via longest common subsequence)
- Embedding cosine similarity (average) using `sentence-transformers`

If you don't have `sentence-transformers` installed, install it with:

```bash
pip install sentence-transformers
```

Notes
-----
- The script is purposely lightweight and uses local models only (for embeddings). It does not call paid external LLM APIs.
- The BLEU implementation is a simple corpus-level n-gram precision + brevity penalty; for more advanced evaluation consider adding `sacrebleu`, `rouge-score`, or `bert-score` to `requirements.txt`.
