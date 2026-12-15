"""Step 2 - Vector search.
Turns chunks into TF-IDF vectors and finds the closest ones to a question (cosine similarity).
Simple and free: no embedding API needed.
"""
import sqlite3

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def search(question, cfg):
    """Return the top_k most similar chunks as (source, text). Empty list if nothing matches."""
    con = sqlite3.connect(cfg["db_path"])
    chunks = con.execute("SELECT source, text FROM chunks").fetchall()
    con.close()

    vectorizer = TfidfVectorizer(stop_words="english")
    vectors = vectorizer.fit_transform([text for _, text in chunks])
    scores = cosine_similarity(vectorizer.transform([question]), vectors)[0]

    best = scores.argsort()[::-1][: cfg["top_k"]]
    return [chunks[i] for i in best if scores[i] > 0]
