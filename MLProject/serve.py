"""
serve.py
Serving sederhana untuk Docker image (Workflow-CI/MLProject).
Model yang dipakai adalah model_pipeline.joblib yang dihasilkan modelling.py
saat build image (lihat Dockerfile).
"""

import re
import string

import joblib
from flask import Flask, request, jsonify

app = Flask(__name__)
pipeline = joblib.load("model_pipeline.joblib")


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"#\w+", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    text = data.get("text", "")
    cleaned = clean_text(text)
    pred = int(pipeline.predict([cleaned])[0])
    proba = float(pipeline.predict_proba([cleaned])[0][pred])
    return jsonify({
        "label": pred,
        "label_name": "hoax" if pred == 1 else "valid",
        "confidence": round(proba, 4),
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
