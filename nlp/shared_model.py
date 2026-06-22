"""
Shared Model — Speed Optimised
================================
Uses cross-encoder/nli-MiniLM2-L6-H768:
  - 80MB vs 1.6GB (bart-large-mnli)
  - ~6x faster inference
  - Nearly identical accuracy for short-label NLI

Key: run_all() batches ALL 4 classification tasks into ONE forward pass
using multi_label=True on a combined label set, then splits by prefix tag.
This eliminates 3 of 4 model round-trips per request.
"""

from transformers import pipeline as hf_pipeline

_classifier = None


def get_classifier():
    global _classifier
    if _classifier is None:
        print("[GuardAI] Loading NLI model (first time only)...")
        _classifier = hf_pipeline(
            "zero-shot-classification",
            model="cross-encoder/nli-MiniLM2-L6-H768",
        )
        print("[GuardAI] Model ready.")
    return _classifier


def run_all(text, intent_labels, severity_labels, distress_labels, problem_labels):
    """
    Single batched inference call for all 4 classification tasks.
    Prefixes each label so we can split results back cleanly.

    Returns:
        (intent, intent_score), (severity, _), (distress, _), (problem, problem_score)
    """
    clf = get_classifier()

    combined = (
        [f"I::{l}" for l in intent_labels] +
        [f"S::{l}" for l in severity_labels] +
        [f"D::{l}" for l in distress_labels] +
        [f"P::{l}" for l in problem_labels]
    )

    result = clf(text, combined, multi_label=True)
    score_map = dict(zip(result["labels"], result["scores"]))

    def best(prefix, labels):
        ranked = sorted(labels, key=lambda l: score_map.get(f"{prefix}::{l}", 0), reverse=True)
        top = ranked[0]
        return top, round(score_map.get(f"{prefix}::{top}", 0), 2)

    return (
        best("I", intent_labels),
        best("S", severity_labels),
        best("D", distress_labels),
        best("P", problem_labels),
    )
