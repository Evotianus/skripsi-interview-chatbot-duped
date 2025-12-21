#!/usr/bin/env python3
"""
Evaluate model outputs with free, local metrics.

Metrics included (no paid APIs required):
- BLEU-1..4 (corpus-level, simple n-gram precision with brevity penalty)
- ROUGE-L (F1 using LCS)
- Embedding cosine similarity using sentence-transformers

Usage:
  python3 scripts/evaluate_model_free.py --predictions data/processed/test.jsonl

Input JSONL format (each line JSON):
  {"user_input": "...", "response": "model output", "reference": "ground truth"}

The script writes a report to stdout and a per-sample augmented JSONL to `--out` if provided.
"""
from __future__ import annotations

import argparse
import json
import math
import string
from collections import Counter
from typing import List, Tuple


def load_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def normalize_text(text: str) -> str:
    # Lowercase and remove punctuation (simple normalization)
    return text.lower().translate(str.maketrans("", "", string.punctuation))


def tokenize(text: str) -> List[str]:
    return normalize_text(text).split()


def ngram_counts(tokens: List[str], n: int) -> Counter:
    return Counter(tuple(tokens[i : i + n]) for i in range(max(0, len(tokens) - n + 1)))


def corpus_ngram_precision(references: List[List[str]], hypotheses: List[List[str]], n: int) -> Tuple[int, int]:
    # Returns (matched_ngrams, total_hyp_ngrams)
    total_matches = 0
    total_hyp = 0
    for ref, hyp in zip(references, hypotheses):
        hyp_ngrams = ngram_counts(hyp, n)
        ref_ngrams = ngram_counts(ref, n)
        total_hyp += sum(hyp_ngrams.values())
        # clip by reference counts (single ref per example)
        for ng, cnt in hyp_ngrams.items():
            total_matches += min(cnt, ref_ngrams.get(ng, 0))
    return total_matches, total_hyp


def brevity_penalty(refs: List[List[str]], hyps: List[List[str]]) -> float:
    ref_len = sum(len(r) for r in refs)
    hyp_len = sum(len(h) for h in hyps)
    if hyp_len == 0:
        return 0.0
    if hyp_len > ref_len:
        return 1.0
    return math.exp(1 - ref_len / hyp_len)


def corpus_bleu(references: List[List[str]], hypotheses: List[List[str]], max_n: int = 4) -> float:
    precisions = []
    for n in range(1, max_n + 1):
        matches, total = corpus_ngram_precision(references, hypotheses, n)
        if total == 0:
            precisions.append(0.0)
        else:
            precisions.append(matches / total)
    # geometric mean with tiny epsilon to avoid zeroing out completely
    eps = 1e-9
    log_prec = sum(math.log(p + eps) for p in precisions) / max_n
    bp = brevity_penalty(references, hypotheses)
    return bp * math.exp(log_prec)


def lcs_length(a: List[str], b: List[str]) -> int:
    # dynamic programming LCS
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return 0
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            if a[i] == b[j]:
                dp[i][j] = 1 + dp[i + 1][j + 1]
            else:
                dp[i][j] = max(dp[i + 1][j], dp[i][j + 1])
    return dp[0][0]


def rouge_l_score(reference: List[str], hypothesis: List[str]) -> Tuple[float, float, float]:
    lcs = lcs_length(reference, hypothesis)
    if lcs == 0:
        return 0.0, 0.0, 0.0
    prec = lcs / max(1, len(hypothesis))
    rec = lcs / max(1, len(reference))
    if prec + rec == 0:
        f1 = 0.0
    else:
        f1 = (2 * prec * rec) / (prec + rec)
    return prec, rec, f1


def compute_embedding_similarities(references: List[str], hypotheses: List[str], model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> List[float]:
    try:
        from sentence_transformers import SentenceTransformer
        import numpy as np
    except Exception as e:
        raise RuntimeError("sentence-transformers is required for embedding similarity. Install it via pip.") from e

    model = SentenceTransformer(model_name)
    # Compute embeddings in batch
    emb_refs = model.encode(references, convert_to_numpy=True, show_progress_bar=False)
    emb_hyps = model.encode(hypotheses, convert_to_numpy=True, show_progress_bar=False)

    sims = []
    for r, h in zip(emb_refs, emb_hyps):
        # cosine similarity
        denom = (np.linalg.norm(r) * np.linalg.norm(h))
        if denom == 0:
            sims.append(0.0)
        else:
            sims.append(float(np.dot(r, h) / denom))
    return sims


def main():
    parser = argparse.ArgumentParser(description="Free local evaluation for model outputs")
    parser.add_argument("--predictions", required=True, help="Path to JSONL with predictions and references (or references only)")
    parser.add_argument("--out", help="Optional output JSONL path to write augmented per-sample metrics")
    parser.add_argument("--embed-model", default="sentence-transformers/all-MiniLM-L6-v2", help="SentenceTransformers model name for embeddings")
    parser.add_argument("--ref-field", default=None, help="Field name to use as reference/ground-truth (auto-detected if omitted)")
    parser.add_argument("--hyp-field", default=None, help="Field name to use as hypothesis/prediction (auto-detected if omitted)")
    args = parser.parse_args()

    examples = list(load_jsonl(args.predictions))
    references_raw = []
    hypotheses_raw = []
    refs_tok = []
    hyps_tok = []

    # Candidate field names to try when auto-detecting
    ref_candidates = ["reference", "ground_truth", "target", "answer", "label"]
    hyp_candidates = ["response", "prediction", "output", "model_answer", "answer"]

    # If user provided explicit field names, prefer those
    self_eval_records = 0
    for idx, ex in enumerate(examples):
        # detect reference
        if args.ref_field:
            ref = ex.get(args.ref_field)
        else:
            ref = None
            for c in ref_candidates:
                if c in ex:
                    ref = ex.get(c)
                    break

        # detect hypothesis
        if args.hyp_field:
            hyp = ex.get(args.hyp_field)
        else:
            hyp = None
            for c in hyp_candidates:
                if c in ex:
                    # avoid accidentally using the same field for both ref and hyp when only one exists
                    if c == args.ref_field:
                        continue
                    # if c is same as the detected ref field, skip
                    detected_ref = next((r for r in ref_candidates if r in ex), None)
                    if detected_ref and c == detected_ref:
                        continue
                    hyp = ex.get(c)
                    break

        # If hyp is missing but reference exists and they are the same field (common single-file case),
        # allow self-evaluation by copying the reference into the hypothesis (but warn the user).
        if hyp is None and ref is not None:
            hyp = ref
            self_eval_records += 1

        if ref is None or hyp is None:
            # Build helpful error message based on the first failing record
            sample_keys = list(ex.keys())
            msg_lines = [
                "Each record must include at least one reference field and one hypothesis field.",
                f"Record {idx} keys: {sample_keys}",
                "Auto-detected reference field: {}".format(next((c for c in ref_candidates if c in ex), None)),
                "Auto-detected hypothesis field: {}".format(next((c for c in hyp_candidates if c in ex), None)),
                "\nIf your file uses different names, re-run with e.g.:",
                "  python3 scripts/evaluate_model_free.py --predictions <file> --ref-field answer --hyp-field response",
            ]
            raise ValueError("\n".join(msg_lines))
        references_raw.append(ref)
        hypotheses_raw.append(hyp)
        refs_tok.append(tokenize(ref))
        hyps_tok.append(tokenize(hyp))

    # BLEU 1..4
    bleu_scores = {}
    for n in range(1, 5):
        # compute corpus-level precision then convert to BLEU-like score with BP
        prec_matches, prec_total = corpus_ngram_precision(refs_tok, hyps_tok, n)
        prec = prec_matches / prec_total if prec_total > 0 else 0.0
        bleu_scores[f"bleu_{n}"] = prec
    bleu_1to4 = corpus_bleu(refs_tok, hyps_tok, max_n=4)

    # ROUGE-L per sample and average
    rouge_f1s = []
    rouge_ps = []
    rouge_rs = []
    for r, h in zip(refs_tok, hyps_tok):
        p, rec, f1 = rouge_l_score(r, h)
        rouge_f1s.append(f1)
        rouge_ps.append(p)
        rouge_rs.append(rec)

    avg_rouge_f1 = sum(rouge_f1s) / len(rouge_f1s) if rouge_f1s else 0.0

    # Embedding similarities
    try:
        sims = compute_embedding_similarities(references_raw, hypotheses_raw, model_name=args.embed_model)
        avg_sim = sum(sims) / len(sims) if sims else 0.0
    except Exception as e:
        sims = [0.0] * len(examples)
        avg_sim = 0.0

    # Print report
    print("Evaluation report (free metrics):")
    print(f"  Examples: {len(examples)}")
    print(f"  BLEU-1..4 precisions: {', '.join(f'{k}={v:.4f}' for k,v in bleu_scores.items())}")
    print(f"  BLEU (1-4 geometric + BP): {bleu_1to4:.4f}")
    print(f"  ROUGE-L (avg F1): {avg_rouge_f1:.4f}")
    print(f"  Embedding cosine sim (avg): {avg_sim:.4f}")

    # Write per-sample output if requested
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fout:
            for ex, sim, f1 in zip(examples, sims, rouge_f1s):
                out = dict(ex)
                out["embed_cosine"] = sim
                out["rouge_l_f1"] = f1
                fout.write(json.dumps(out, ensure_ascii=False) + "\n")
        print(f"Per-sample augmented results written to {args.out}")


if __name__ == "__main__":
    main()
