"""Text cleaning used for both training and prediction.

The same function has to be used in both places, otherwise the vocabulary
learned during training will not match what the website sends to the model.
"""
import re
from functools import lru_cache

from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

stemmer = PorterStemmer()
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
NON_LETTERS = re.compile(r"[^a-z\s]")


@lru_cache(maxsize=None)
def stem_word(word):
    # stemming is slow on 6000+ long articles, so cache every word we see
    return stemmer.stem(word)


def tokenize(text):
    """lowercase -> drop urls -> keep letters only -> split into words"""
    text = str(text).lower()
    text = URL_PATTERN.sub(" ", text)
    text = NON_LETTERS.sub(" ", text)
    return text.split()


def clean_text(text):
    """Full pipeline: tokenize, remove stop words, stem."""
    words = [
        stem_word(w)
        for w in tokenize(text)
        if len(w) > 2 and w not in ENGLISH_STOP_WORDS
    ]
    return " ".join(words)
