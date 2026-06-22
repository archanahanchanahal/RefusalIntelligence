from flask import Flask, request, jsonify, render_template
from nlp.pipeline_runner import analyse
from nlp.shared_model import get_classifier
from decision.risk_engine import assess_risk
from decision.response_engine import generate_response

app = Flask(__name__)

# Pre-warm model at startup so first request isn't slow
get_classifier()


@app.route("/chat", methods=["POST"])
def chat():
    try:
        data = request.get_json(silent=True) or {}
        user_input = (data.get("message") or "").strip()

        if not user_input:
            return jsonify({"response": {"message": "Please describe your situation.", "suggestions": None}})

        # Single batched pipeline call
        analysis = analyse(user_input)

        risk = assess_risk(
            analysis["intent"],
            analysis["severity"],
            analysis["distress"],
            analysis["problem_category"],
        )

        result = generate_response(
            user_input,
            analysis["intent"],
            risk,
            analysis["problem_category"],
            analysis["severity"],
            analysis["distress"],
        )

        return jsonify({
            "response": result,
            "analysis": {
                "intent": analysis["intent"],
                "severity": analysis["severity"],
                "distress": analysis["distress"],
                "problem_category": analysis["problem_category"],
                "confidence": analysis["confidence"],
                "risk_level": risk,
            }
        })

    except Exception as e:
        return jsonify({
            "response": {
                "message": "⚠️ Unable to process this request safely. Please try again.",
                "suggestions": None,
            },
            "error": str(e)
        }), 500


@app.route("/", methods=["GET"])
def home():
    return render_template("home.html")

@app.route("/assess", methods=["GET"])
def assess_page():
    return render_template("assess.html")

@app.route("/about", methods=["GET"])
def about_page():
    return render_template("about.html")


if __name__ == "__main__":
    app.run(debug=False)
