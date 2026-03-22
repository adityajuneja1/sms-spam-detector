import os
import re
import pickle
from flask import Flask, request, jsonify

app = Flask(__name__)

# Load model at startup
with open(os.path.join(os.path.dirname(__file__), "model.pkl"), "rb") as f:
    pipeline = pickle.load(f)

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "URL", text)
    text = re.sub(r"\d+", "NUM", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

@app.route("/", methods=["GET"])
def home():
    return jsonify({"service": "SMS Spam Detection API", "status": "running"})

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True, silent=True)
    if not data or "message" not in data:
        return jsonify({"error": "Missing 'message' field in JSON body."}), 400

    raw_message = str(data["message"]).strip()
    if not raw_message:
        return jsonify({"error": "'message' field cannot be empty."}), 400

    cleaned = clean_text(raw_message)
    prediction = pipeline.predict([cleaned])[0]
    probabilities = pipeline.predict_proba([cleaned])[0]

    return jsonify({
        "message": raw_message,
        "prediction": "spam" if prediction == 1 else "ham",
        "confidence": round(float(probabilities[prediction]), 4),
        "spam_probability": round(float(probabilities[1]), 4),
        "ham_probability": round(float(probabilities[0]), 4),
    })

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)