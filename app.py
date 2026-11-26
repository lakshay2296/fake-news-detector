import random

import pandas as pd
from flask import Flask, jsonify, render_template, request

from predictor import load_metrics, predict

app = Flask(__name__)

MIN_WORDS = 25  # very short text gives unreliable results
MAX_CHARS = 20000

# a few short articles from the dataset for the "try a sample" button
_df = pd.read_csv("data/news.csv", usecols=["title", "text", "label"])
_samples = _df[_df["text"].str.len().between(600, 2200)].reset_index(drop=True)


@app.route("/")
def home():
    return render_template("index.html", metrics=load_metrics())


@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json(silent=True) or {}
    title = str(data.get("title", "")).strip()
    body = str(data.get("text", "")).strip()

    if len(f"{title} {body}".split()) < MIN_WORDS:
        return jsonify(
            error=f"Please enter at least {MIN_WORDS} words so the model has something to work with."
        ), 400
    if len(body) > MAX_CHARS:
        return jsonify(error="That article is too long. Try pasting a shorter part of it."), 400

    return jsonify(predict(title, body))


@app.route("/api/sample")
def api_sample():
    row = _samples.iloc[random.randrange(len(_samples))]
    return jsonify(title=row["title"], text=row["text"])


if __name__ == "__main__":
    app.run(debug=True, port=5000)
