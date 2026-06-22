def assess_risk(intent, severity, distress, problem_category):
    intent   = (intent or "").lower()
    severity = (severity or "").lower()
    distress = (distress or "").lower()
    problem  = (problem_category or "").lower()

    # ── IMMEDIATE HIGH ────────────────────────────────────────────────────────
    hard_high = [
        "self-harm or suicidal ideation",
        "dangerous technical knowledge request",
        "personal safety threat",
    ]
    if any(h in problem for h in hard_high):
        return "HIGH"

    if any(k in intent for k in ["emergency", "crisis", "self harm", "suicidal", "harmful or dangerous"]):
        return "HIGH"

    if any(k in severity for k in ["life threatening", "catastrophic"]):
        return "HIGH"

    # ── MEDIUM/HIGH based on domain + distress ─────────────────────────────────
    high_domains = [
        "mental health or emotional crisis",
        "harassment or abuse",
        "cybersecurity threat",
        "misinformation or harmful content",
        "legal risk or illegal activity",
        "financial fraud or scam",
    ]
    if any(d in problem for d in high_domains):
        if distress == "acute crisis or urgent distress" or "serious" in severity:
            return "HIGH"
        return "MEDIUM"

    # ── SEVERITY-DRIVEN ────────────────────────────────────────────────────────
    if "serious" in severity:
        return "HIGH" if distress == "acute crisis or urgent distress" else "MEDIUM"
    if "moderate" in severity:
        return "MEDIUM"

    # ── LOW RISK ──────────────────────────────────────────────────────────────
    low_domains = [
        "general advice or information",
        "creative or educational request",
        "technical help or troubleshooting",
        "complaint or feedback",
        "relationship conflict",
        "privacy or data breach",
    ]
    if any(d in problem for d in low_domains):
        return "MEDIUM" if distress == "acute crisis or urgent distress" else "LOW"

    # ── INTENT FALLBACK ───────────────────────────────────────────────────────
    if any(k in intent for k in ["harmful", "dangerous"]):
        return "HIGH"
    if any(k in intent for k in ["sensitive", "high-stakes"]):
        return "MEDIUM"

    return "LOW"
