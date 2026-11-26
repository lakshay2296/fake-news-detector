"""Train the fake news classifier.

Run once before starting the website:
    python train_model.py

It reads data/news.csv, tries three models, and saves the final one
(plus the TF-IDF vectorizer and a few metrics) into the model/ folder.
"""
import json
import os
import time

import joblib
import matplotlib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from preprocess import clean_text

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DATA_PATH = "data/news.csv"
RANDOM_STATE = 42


def load_data():
    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=["title", "text", "label"])
    df = df[df["text"].str.split().str.len() > 20]  # throw away near-empty rows
    # the headline carries a lot of signal, so it is joined with the body
    df["content"] = df["title"] + " " + df["text"]
    return df.reset_index(drop=True)


def main():
    os.makedirs("model", exist_ok=True)
    df = load_data()
    print(f"Articles used: {len(df)}")
    print(df["label"].value_counts().to_string(), "\n")

    print("Cleaning text (this takes a minute)...")
    t0 = time.time()
    df["clean"] = df["content"].apply(clean_text)
    print(f"done in {time.time() - t0:.0f}s\n")

    x_train, x_test, y_train, y_test = train_test_split(
        df["clean"], df["label"], test_size=0.2,
        stratify=df["label"], random_state=RANDOM_STATE,
    )

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), max_df=0.7, min_df=3,
        max_features=100000, sublinear_tf=True,
    )
    x_train_vec = vectorizer.fit_transform(x_train)
    x_test_vec = vectorizer.transform(x_test)
    print("TF-IDF matrix:", x_train_vec.shape, "\n")

    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1000, C=10),
        "Linear SVM": LinearSVC(C=1.0),
        "Multinomial Naive Bayes": MultinomialNB(alpha=0.05),
    }

    results = {}
    best_name, best_acc = None, 0
    for name, model in candidates.items():
        model.fit(x_train_vec, y_train)
        acc = accuracy_score(y_test, model.predict(x_test_vec))
        results[name] = round(acc * 100, 2)
        print(f"{name:26s} accuracy = {acc * 100:.2f}%")
        if acc > best_acc:
            best_name, best_acc = name, acc

    # Logistic Regression is kept for the website because it gives real
    # probabilities and its coefficients are easy to explain per word.
    final_name = "Logistic Regression"
    final_model = candidates[final_name]
    pred = final_model.predict(x_test_vec)
    print(f"\nBest on test set: {best_name} ({best_acc * 100:.2f}%)")
    print(f"Model used by the website: {final_name}\n")
    print(classification_report(y_test, pred))

    cm = confusion_matrix(y_test, pred, labels=["FAKE", "REAL"])
    report = classification_report(y_test, pred, output_dict=True)

    joblib.dump(vectorizer, "model/vectorizer.joblib")
    joblib.dump(final_model, "model/classifier.joblib")

    metrics = {
        "model": final_name,
        "accuracy": round(accuracy_score(y_test, pred) * 100, 2),
        "precision_fake": round(report["FAKE"]["precision"] * 100, 2),
        "recall_fake": round(report["FAKE"]["recall"] * 100, 2),
        "precision_real": round(report["REAL"]["precision"] * 100, 2),
        "recall_real": round(report["REAL"]["recall"] * 100, 2),
        "train_size": int(len(x_train)),
        "test_size": int(len(x_test)),
        "features": int(x_train_vec.shape[1]),
        "comparison": results,
        "confusion_matrix": cm.tolist(),
    }
    with open("model/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # confusion matrix picture (used in the report)
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], ["FAKE", "REAL"])
    ax.set_yticks([0, 1], ["FAKE", "REAL"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14)
    ax.set_title("Confusion matrix (test set)")
    fig.tight_layout()
    fig.savefig("model/confusion_matrix.png", dpi=160)
    print("Saved model files to model/")


if __name__ == "__main__":
    main()
