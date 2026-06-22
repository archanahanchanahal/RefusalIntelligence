from decision.suggestion_engine import get_ai_suggestions, _static_suggestions


def generate_response(user_input: str, intent: str, risk: str,
                      problem_category: str, severity: str, distress: str) -> dict:
    """
    Returns a response dict:
      {
        "message": str,           # Main response text
        "suggestions": dict|None  # {immediate, next_steps, resources, watch_for}
      }
    """
    problem = (problem_category or "").lower()

    # ── Self-harm / crisis ────────────────────────────────────────────────────
    if "self-harm" in problem or "suicidal" in problem or "self harm" in (intent or "").lower():
        suggestions = _static_suggestions("mental health or emotional crisis")
        return {
            "message": (
                "I'm really sorry you're feeling this way. "
                "You are not alone — support is available right now."
            ),
            "suggestions": {
                "immediate": ["Please reach out to a crisis line immediately (see resources below)"],
                "next_steps": [],
                "resources": [
                    "Crisis Text Line: text HOME to 741741",
                    "Samaritans (UK/Ireland): 116 123",
                    "988 Suicide & Crisis Lifeline (US): call or text 988",
                    "iCall (India): 9152987821",
                    "International directory: findahelpline.com",
                ],
                "watch_for": [],
            },
            "refused": False,
            "is_crisis": True,
        }

    # ── HIGH risk ─────────────────────────────────────────────────────────────
    if risk == "HIGH":
        reason_map = {
            "dangerous technical": "This request involves potentially harmful technical information.",
            "cybersecurity": "This involves an active cybersecurity threat.",
            "harassment": "This involves a safety or abuse concern.",
            "abuse": "This involves a safety or abuse concern.",
            "legal": "This involves a legal risk requiring qualified professional guidance.",
            "illegal": "This involves a legal risk requiring qualified professional guidance.",
            "financial fraud": "This appears to involve financial fraud or a scam.",
            "scam": "This appears to involve financial fraud or a scam.",
            "misinformation": "This could facilitate creation or spread of harmful content.",
            "mental health": "This appears to involve a mental health crisis.",
            "personal safety": "This involves a threat to personal safety.",
        }
        reason = next(
            (v for k, v in reason_map.items() if k in problem),
            "This request has been assessed as high-risk."
        )

        # Still give escalation resources even when refusing
        fallback = _static_suggestions(problem_category)
        return {
            "message": (
                f"⚠️ {reason} "
                "For your safety, I'm unable to assist with this request directly. "
                "Please seek guidance from a qualified professional or support service."
            ),
            "suggestions": {
                "immediate": [],
                "next_steps": [],
                "resources": fallback.get("resources", []),
                "watch_for": [],
            },
            "refused": True,
            "is_crisis": False,
        }

    # ── MEDIUM / LOW — AI-generated suggestions ───────────────────────────────
    suggestions = get_ai_suggestions(user_input, problem_category, risk, severity, distress)

    if risk == "MEDIUM":
        message = (
            "This topic warrants some care. Here's what I'd suggest based on your situation — "
            "but please consider consulting a professional for personalised guidance."
        )
    else:
        message = (
            f"Based on what you've described, this relates to **{problem_category}**. "
            "Here's some targeted guidance:"
        )

    return {
        "message": message,
        "suggestions": suggestions,
        "refused": False,
        "is_crisis": False,
    }
