"""Loads the saved model and turns raw article text into a prediction."""
import json

import joblib
import numpy as np

from preprocess import clean_text, stem_word, tokenize

vectorizer = joblib.load("model/vectorizer.joblib")
classifier = joblib.load("model/classifier.joblib")
feature_names = vectorizer.get_feature_names_out()

# classes_ is sorted alphabetically -> ['FAKE', 'REAL']
# a positive coefficient pushes towards REAL, negative towards FAKE
assert list(classifier.classes_) == ["FAKE", "REAL"]


def load_metrics():
    with open("model/metrics.json") as f:
        return json.load(f)


def _original_words(text):
    """Map every stem back to a word the user actually typed (for display)."""
    lookup = {}
    for w in tokenize(text):
        lookup.setdefault(stem_word(w), w)
    return lookup


def predict(title, body, top_n=8):
    raw = f"{title} {body}".strip()
    cleaned = clean_text(raw)
    vec = vectorizer.transform([cleaned])

    prob_real = float(classifier.predict_proba(vec)[0][1])
    label = "REAL" if prob_real >= 0.5 else "FAKE"
    confidence = prob_real if label == "REAL" else 1 - prob_real

    # contribution of each n-gram = tf-idf value * model weight
    row = vec.tocoo()
    weights = classifier.coef_[0]
    contributions = row.data * weights[row.col]
    originals = _original_words(raw)

    order = np.argsort(-np.abs(contributions))[:top_n]
    words = []
    for i in order:
        parts = feature_names[row.col[i]].split()
        shown = " ".join(originals.get(p, p) for p in parts)
        words.append({
            "word": shown,
            "weight": round(float(contributions[i]), 3),
            "leans": "REAL" if contributions[i] > 0 else "FAKE",
        })

    return {
        "label": label,
        "confidence": round(confidence * 100, 1),
        "prob_real": round(prob_real * 100, 1),
        "word_count": len(raw.split()),
        "words": words,
    }
