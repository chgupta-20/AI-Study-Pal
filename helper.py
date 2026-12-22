import os
import re
from collections import Counter
import joblib
import pandas as pd
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

clf = joblib.load(os.path.join(BASE_DIR, "models", "quiz_clf.joblib"))
vec = joblib.load(os.path.join(BASE_DIR, "models", "vectorizer.joblib"))
study_df = pd.read_csv(os.path.join(BASE_DIR, "data", "study_data_clean.csv"))
quiz_df = pd.read_csv(os.path.join(BASE_DIR, "data", "quiz_data_clean.csv"))

stop_words = set(stopwords.words("english"))

def clean_text(s, keep_numbers=True):
    s = str(s).lower()
    s = re.sub(r"\s+", " ", s)
    if keep_numbers:
        s = re.sub(r"[^\w\s]", "", s)
    else:
        s = re.sub(r"[^a-z\s]", "", s)
    return s.strip()

def tokenize_no_stop(s, keep_numbers=True):
    tokens = word_tokenize(clean_text(s, keep_numbers=keep_numbers))
    return [w for w in tokens if w not in stop_words]

def predict_difficulty(question):
    X = vec.transform([clean_text(question)])
    return clf.predict(X)[0]

def generate_plan(subject, hours):
    return f"Study {subject} for {hours} hours: 50% practice, 30% reading, 20% revision."

def make_tip(paragraph, k=3):
    tokens = tokenize_no_stop(paragraph)
    top = [w for w, _ in Counter(tokens).most_common(k)]
    return "Study tip: Focus on " + ", ".join(top) + " daily."

def extractive_summary(paragraph, top_n=2):
    sents = sent_tokenize(paragraph)
    if len(sents) <= top_n:
        return paragraph
    vec_tfidf = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vec_tfidf.fit_transform(sents)
    sent_scores = tfidf_matrix.sum(axis=1).A1
    top_indices = sorted(range(len(sents)), key=lambda i: sent_scores[i], reverse=True)[:top_n]
    top_indices.sort()
    return " ".join(sents[i] for i in top_indices)

def get_study_paragraph(subject):
    subset = study_df[study_df["subject"].str.lower() == subject.strip().lower()]
    if subset.empty:
        return None
    return subset["text"].iloc[0]

def get_random_quiz(subject):
    subset = quiz_df[quiz_df["subject"].str.lower() == subject.strip().lower()]
    if subset.empty:
        return {"question": "No quiz questions available for this subject.", "difficulty": "N/A"}
    row = subset.sample(n=1).iloc[0]
    return {"question": row["question"], "difficulty": row["difficulty"]}
