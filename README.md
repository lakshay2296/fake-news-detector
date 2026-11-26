# NewsCheck - Fake News Detection using NLP

A small Flask website that checks whether a news article looks **real or fake**.
The model is trained on the *Fake or Real News* dataset using TF-IDF features
and Logistic Regression, and the site shows which words influenced each result.

**Result:** 94.25% accuracy on a held-out test set (1,218 articles).

| Model | Test accuracy |
|---|---|
| Logistic Regression (used in website) | 94.25% |
| Linear SVM | 94.83% |
| Multinomial Naive Bayes | 92.04% |

## Tech stack
Python, Flask, scikit-learn, NLTK (Porter stemmer), pandas, HTML/CSS/JavaScript.

## Setup
```bash
git clone <your-repo-url>
cd fake-news-detector

python -m venv venv
venv\Scripts\activate          # Linux/Mac: source venv/bin/activate
pip install -r requirements.txt

python train_model.py          # run once, creates model/*.joblib
python app.py
```
Open http://127.0.0.1:5000 in your browser.

## Dataset
`data/news.csv` is the Fake or Real News dataset (6,335 articles, 6,087 used after removing near-empty rows; columns `id, title, text, label`),
taken from https://github.com/lutzhamel/fake-news (`data/fake_or_real_news.csv`).
If the file is missing, download it from that repo and save it as `data/news.csv`.

## Project structure
```
app.py             Flask server and API routes (/, /api/predict, /api/sample)
predictor.py       loads the model and explains a prediction
preprocess.py      text cleaning (tokenize, stop words, stemming)
train_model.py     trains and compares 3 models, saves the final one
data/news.csv      dataset
model/             created by train_model.py (metrics.json, confusion_matrix.png, *.joblib)
templates/         index.html
static/            style.css, script.js
```

## How it works
1. **Clean** - lowercase, remove links and symbols, drop stop words, stem.
2. **TF-IDF** - unigrams and bigrams (max 100,000 features).
3. **Classify** - Logistic Regression gives a probability of fake/real.
4. **Explain** - top words by (TF-IDF value x model weight) are shown.

## Limitations
- The model learns writing style in this dataset (mostly political news from ~2016); it does **not** fact-check.
- Very short text gives weak results, so the site requires at least 25 words.

## Future work
Newer/larger datasets, BERT/LSTM models, URL input, browser extension, Hindi support, user feedback for retraining.
