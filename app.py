from pathlib import Path

from flask import Flask, jsonify, render_template, request

from recommender import JarvisRecommender


app = Flask(__name__)

# Load the recommendation engine once when the app starts.
DATA_FILE = Path(__file__).parent / "data" / "recommendations_structured.csv"
recommender = JarvisRecommender(DATA_FILE)


def build_recommendation_payload(query, top_n=4):
    cleaned_query = query.strip()

    if not cleaned_query:
        return None

    return {
        "query": cleaned_query,
        "mood_label": recommender.predict_mood(cleaned_query),
        "results": recommender.get_recommendations(cleaned_query, top_n=top_n),
    }


@app.route("/", methods=["GET", "POST"])
def home():
    query = ""
    results = []
    mood_label = None
    error = None
    categories = recommender.get_categories()

    if request.method == "POST":
        query = request.form.get("user_input", "").strip()

        if not query:
            error = "Please enter a message so the assistant can help you."
        else:
            mood_label = recommender.predict_mood(query)
            results = recommender.get_display_results(query, per_category_limit=4)

    return render_template(
        "index.html",
        query=query,
        results=results,
        mood_label=mood_label,
        error=error,
        categories=categories,
    )


@app.route("/api/recommend", methods=["GET", "POST"])
def api_recommend():
    if request.method == "POST":
        request_data = request.get_json(silent=True) or {}
        query = (
            request_data.get("message")
            or request.form.get("message")
            or request.form.get("user_input", "")
        )
        top_n = request_data.get("top_n", request.form.get("top_n", 4))
    else:
        query = request.args.get("message") or request.args.get("q", "")
        top_n = request.args.get("top_n", 4)

    try:
        top_n = max(1, min(int(top_n), 5))
    except (TypeError, ValueError):
        top_n = 4

    payload = build_recommendation_payload(query, top_n=top_n)

    if payload is None:
        return jsonify(
            {
                "error": "Please provide a message using 'message' or 'q'.",
                "results": [],
            }
        ), 400

    return jsonify(payload)


if __name__ == "__main__":
    app.run(debug=True)
