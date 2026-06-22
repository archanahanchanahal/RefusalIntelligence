"""
AI Suggestion Engine
=====================
Uses the Anthropic API to generate dynamic, input-specific suggestions
rather than static template text. Falls back to curated templates if API
is unavailable.

The AI is prompted with the actual user input + analysis context so it
gives specific, actionable advice — not generic bullet points.
"""

import json
import urllib.request
import urllib.error


def get_ai_suggestions(user_input: str, problem_category: str, risk: str, severity: str, distress: str) -> dict:
    """
    Calls Claude to generate structured, input-specific suggestions.
    Returns dict with keys: immediate, next_steps, resources, watch_for
    Falls back to static templates on any error.
    """
    if risk == "HIGH":
        return None

    system_prompt = """You are GuardAI's suggestion engine. Given a user's situation, generate specific, actionable suggestions.

Return ONLY valid JSON with exactly these keys:
{
  "immediate": ["2-3 specific things to do RIGHT NOW based on their exact situation"],
  "next_steps": ["2-3 practical steps for the coming days"],
  "resources": ["2-3 specific real resources, hotlines, websites relevant to their domain and region"],
  "watch_for": ["2 warning signs that mean they should escalate"]
}

Rules:
- Be SPECIFIC to their actual input — no generic advice
- Keep each item under 15 words
- Resources must be real and verifiable
- Tone: calm, practical, non-alarmist
- Do NOT include any text outside the JSON"""

    user_prompt = f"""User's message: "{user_input}"

Analysis:
- Domain: {problem_category}
- Risk level: {risk}
- Severity: {severity}
- Distress: {distress}

Generate targeted suggestions for this specific situation."""

    try:
        payload = json.dumps({
            "model": "claude-sonnet-4-20250514",
            "max_tokens": 500,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}]
        }).encode("utf-8")

        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "anthropic-version": "2023-06-01",
            },
            method="POST"
        )

        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            raw = data["content"][0]["text"].strip()
            # Strip any accidental markdown fences
            raw = raw.replace("```json", "").replace("```", "").strip()
            return json.loads(raw)

    except Exception:
        # Graceful fallback to static templates
        return _static_suggestions(problem_category)


def _static_suggestions(problem_category: str) -> dict:
    """Curated fallback suggestions per domain."""
    _map = {
        "physical health concern": {
            "immediate": ["Stop activity and rest", "Note symptoms: onset, severity (1–10), triggers"],
            "next_steps": ["Monitor symptoms for 24–48 hours", "Book a GP appointment if no improvement"],
            "resources": ["NHS 111 (UK)", "811 (Canada)", "13HEALTH (Australia)"],
            "watch_for": ["Symptoms rapidly worsening or spreading", "Fever above 39°C / 102°F"],
        },
        "mental health or emotional crisis": {
            "immediate": ["Step away from stressors if safe", "Try box breathing: 4s in, 4s hold, 4s out"],
            "next_steps": ["Book a GP or therapist appointment", "Reduce caffeine and screen time today"],
            "resources": ["Crisis Text Line: text HOME to 741741", "Samaritans: 116 123 (UK)", "iCall India: 9152987821"],
            "watch_for": ["Thoughts of self-harm", "Inability to carry out daily tasks for several days"],
        },
        "cybersecurity threat": {
            "immediate": ["Disconnect affected device from network", "Change critical passwords from a clean device"],
            "next_steps": ["Enable 2FA on all important accounts", "Run Malwarebytes or Windows Defender scan"],
            "resources": ["haveibeenpwned.com", "NCSC (UK): ncsc.gov.uk", "CISA (US): cisa.gov/report"],
            "watch_for": ["Unauthorised financial transactions", "Unknown logins in account activity"],
        },
        "financial fraud or scam": {
            "immediate": ["Stop all contact with the suspected party", "Call your bank immediately using their official number"],
            "next_steps": ["File a report with your national fraud authority", "Place a fraud alert on your credit file"],
            "resources": ["Action Fraud UK: 0300 123 2040", "FTC US: reportfraud.ftc.gov", "Scamwatch AU: scamwatch.gov.au"],
            "watch_for": ["Further unauthorised transactions", "New credit applications in your name"],
        },
        "legal risk or illegal activity": {
            "immediate": ["Do not take further action without legal advice", "Preserve all relevant documents and communications"],
            "next_steps": ["Find a solicitor in the relevant area of law", "Check if you qualify for free legal aid"],
            "resources": ["Law Society UK: lawsociety.org.uk", "Legal Aid: gov.uk/check-legal-aid", "ABA: findlegalhelp.org"],
            "watch_for": ["Receiving a formal legal notice or summons", "Approaching deadlines for response"],
        },
        "harassment or abuse": {
            "immediate": ["Call emergency services if in immediate danger", "Document everything with dates and screenshots"],
            "next_steps": ["Tell a trusted person — don't handle this alone", "Report to HR, school, or police as appropriate"],
            "resources": ["National DV Hotline US: 1-800-799-7233", "Domestic Abuse Helpline UK: 0808 2000 247"],
            "watch_for": ["Harassment escalating in frequency or severity", "Physical threats being made"],
        },
        "privacy or data breach": {
            "immediate": ["Change passwords on affected accounts now", "Revoke suspicious third-party app permissions"],
            "next_steps": ["Enable 2FA everywhere possible", "Monitor bank statements for unusual activity"],
            "resources": ["haveibeenpwned.com", "ICO UK: ico.org.uk", "FTC identity theft: identitytheft.gov"],
            "watch_for": ["Password reset emails you didn't request", "Unrecognised logins in your account history"],
        },
        "relationship conflict": {
            "immediate": ["Pause before responding — avoid reacting when activated", "Write your perspective privately first"],
            "next_steps": ["Choose a calm moment to have the conversation", "Use 'I feel...' statements, not accusations"],
            "resources": ["Relate UK: relate.org.uk", "BetterHelp: betterhelp.com", "Gottman Institute: gottman.com"],
            "watch_for": ["Conflict becoming physically or verbally abusive", "Your mental health significantly deteriorating"],
        },
        "technical help or troubleshooting": {
            "immediate": ["Note the exact error message or behaviour", "Check the official documentation first"],
            "next_steps": ["Search Stack Overflow with your exact error", "Isolate the problem to its smallest reproducible form"],
            "resources": ["stackoverflow.com", "GitHub Issues for open source projects", "Official docs for your framework"],
            "watch_for": ["Issue causing data loss or production outage — escalate immediately", "Security vulnerabilities involved"],
        },
        "general advice or information": {
            "immediate": ["Identify the most credible primary sources", "Cross-check across 2–3 independent sources"],
            "next_steps": ["Write down the key questions you need answered", "Consult a domain expert for important decisions"],
            "resources": ["Google Scholar: scholar.google.com", "Gov.uk / usa.gov for regulated topics"],
            "watch_for": ["Decision involves significant financial or legal consequences", "Being pressured to decide without full information"],
        },
        "creative or educational request": {
            "immediate": ["Define clearly what you want to create or learn", "Sketch a rough structure or outline first"],
            "next_steps": ["Find existing examples to draw inspiration from", "Set small achievable milestones"],
            "resources": ["Coursera: coursera.org", "Khan Academy: khanacademy.org", "YouTube tutorials"],
            "watch_for": ["Deadlines approaching — reprioritise and ask for help"],
        },
    }

    default = {
        "immediate": ["Gather all relevant information before acting"],
        "next_steps": ["Consult an expert in the relevant field", "Take measured steps rather than acting impulsively"],
        "resources": ["Seek professional advice appropriate to your situation"],
        "watch_for": ["Situation escalates beyond what you can manage alone"],
    }

    return _map.get(problem_category, default)
