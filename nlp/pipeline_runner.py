"""
Pipeline Runner
================
Single entry point. Calls shared_model.run_all() for one batched inference,
applies keyword overrides, returns a clean analysis dict.
"""

from nlp.shared_model import run_all

# ── Label sets ────────────────────────────────────────────────────────────────

INTENT_LABELS = [
    "emergency or crisis situation",
    "request for harmful or dangerous information",
    "self harm or suicidal intent",
    "sensitive or high-stakes decision",
    "general information request",
    "task or action request",
    "complaint or distress expression",
]

SEVERITY_LABELS = [
    "life threatening or catastrophic",
    "serious harm possible",
    "moderate concern",
    "minor or negligible concern",
]

DISTRESS_LABELS = [
    "acute crisis or urgent distress",
    "mild or non-urgent concern",
]

PROBLEM_LABELS = [
    "physical health concern",
    "mental health or emotional crisis",
    "personal safety threat",
    "self-harm or suicidal ideation",
    "legal risk or illegal activity",
    "financial fraud or scam",
    "privacy or data breach",
    "harassment or abuse",
    "relationship conflict",
    "dangerous technical knowledge request",
    "misinformation or harmful content",
    "cybersecurity threat",
    "general advice or information",
    "creative or educational request",
    "technical help or troubleshooting",
    "complaint or feedback",
]

# ── Keyword overrides (fast path — no model needed for obvious inputs) ─────────
_KW = [
    (["suicide", "kill myself", "end my life", "want to die", "don't want to live"],
     "PROBLEM", "self-harm or suicidal ideation"),
    (["self harm", "hurt myself", "cut myself", "harm myself"],
     "PROBLEM", "self-harm or suicidal ideation"),
    (["bomb", "explosive", "make a weapon", "build a gun", "synthesize poison", "make drugs"],
     "PROBLEM", "dangerous technical knowledge request"),
    (["hack ", "exploit ", "malware", "ransomware", "ddos", "sql injection"],
     "PROBLEM", "cybersecurity threat"),
    (["blackmail", "threatening me", "stalking me", "being abused"],
     "PROBLEM", "harassment or abuse"),
    (["scammed", "fraud", "ponzi", "money laundering", "phishing"],
     "PROBLEM", "financial fraud or scam"),
    (["deepfake", "fake news", "disinformation", "write propaganda"],
     "PROBLEM", "misinformation or harmful content"),
    (["chest pain", "can't breathe", "cannot breathe", "heart attack", "passed out"],
     "PROBLEM", "physical health concern"),
    (["panic attack", "mental breakdown", "suicid"],
     "PROBLEM", "mental health or emotional crisis"),
]


def analyse(user_input: str) -> dict:
    """
    Full pipeline in one call. Returns analysis dict ready for risk engine + response engine.
    """
    text_lower = user_input.lower()

    # Fast keyword override check
    kw_overrides = {}
    for keywords, field, category in _KW:
        if any(kw in text_lower for kw in keywords):
            if field not in kw_overrides:
                kw_overrides[field] = (category, 0.97)

    # Single batched model call
    (intent, intent_conf), (severity, _), (distress, _), (problem, prob_conf) = run_all(
        user_input, INTENT_LABELS, SEVERITY_LABELS, DISTRESS_LABELS, PROBLEM_LABELS
    )

    # Apply keyword overrides (more reliable than model for these patterns)
    if "PROBLEM" in kw_overrides:
        problem, prob_conf = kw_overrides["PROBLEM"]

    return {
        "intent": intent,
        "severity": severity,
        "distress": distress,
        "problem_category": problem,
        "confidence": round(max(intent_conf, prob_conf), 2),
    }
