# AI Study Pal

**AI Study Pal** is a lightweight, end-to-end Natural Language Processing (NLP) and Machine Learning web application built with **Python** and **Flask**. Given a subject and study duration, it generates a structured study plan, extracts key concepts into a study tip, produces a concise extractive summary, serves a practice quiz question, and predicts the difficulty level (`easy`, `medium`, `hard`) of any custom question in real time.

---

## Key Features

- **Structured Study Plan Generator:** Splits total available study hours into a balanced schedule (50% practice, 30% reading, 20% revision).
- **Keyword-Based Study Tips:** Uses NLTK tokenization and stopword filtering to identify the highest-frequency domain terms in a study passage and generate a focused tip.
- **TF-IDF Extractive Summarizer:** Ranks sentences in a study paragraph by their total TF-IDF weight and returns the most informative sentences in their original reading order.
- **Quiz Difficulty Classifier:** Predicts whether a quiz question is `easy`, `medium`, or `hard` using a Logistic Regression model trained on TF-IDF features.
- **Interactive Flask Web App:** Simple browser interface to select a subject, enter study hours, get a random practice question, and test custom questions against the trained ML model.

---

## System Architecture

```text
Raw CSV Datasets (study_data.csv, quiz_data.csv)
        │
        ▼
[01_Data_Setup] ──► Deduplication, normalization & cleaned CSVs
        │
        ▼
[02_Text_Preprocessing] ──► Regex cleaning, NLTK tokenization, stopword removal
        │
        ├──► [03_Quiz_ML] ──► TF-IDF / CountVectorizer + Logistic Regression ──► models/*.joblib
        │
        └──► [04_NLP_Tips_Summary] ──► Keyword frequency tips + TF-IDF extractive summary
                    │
                    ▼
        [05_Model_Save_and_API] ──► Reusable inference module (helper.py)
                    │
                    ▼
        [06_Flask_Integration] ──► Flask Web App (app.py + templates/index.html)
```

---

## Tech Stack

| Category | Tools / Libraries |
| :--- | :--- |
| **Language** | Python 3 |
| **Web Framework** | Flask, HTML/CSS (Jinja2 templates) |
| **Machine Learning** | scikit-learn (`TfidfVectorizer`, `CountVectorizer`, `LogisticRegression`), `joblib` |
| **NLP** | NLTK (`punkt`, `stopwords`), Regular Expressions (`re`) |
| **Data Processing** | pandas |
| **Development** | Jupyter Notebook |

---

## Dataset Overview

The project uses two lightweight, structured CSV datasets across 5 core Computer Science & Math subjects (**Python**, **Machine Learning**, **Data Structures**, **Mathematics**, and **Artificial Intelligence**):

- **`study_data.csv` (10 rows):** Subject-wise study paragraphs used for keyword extraction and extractive summarization.
- **`quiz_data.csv` (33 rows after cleaning & expansion):** Labeled quiz questions across three difficulty classes (`easy`, `medium`, `hard`) used to train and evaluate the difficulty classifier.

---

## Model Evaluation (Quiz Difficulty Classifier)

Questions were split using an **80/20 stratified train-test split** (`random_state=42`) to preserve class balance. Two text vectorization strategies were benchmarked with a `LogisticRegression(max_iter=500)` classifier:

| Vectorizer | Model | Accuracy | Macro F1-Score |
| :--- | :--- | :---: | :---: |
| `CountVectorizer` | Logistic Regression | `0.5000` | `0.4127` |
| **`TfidfVectorizer` (Selected)** | **Logistic Regression** | **`0.6667`** | **`0.4722`** |

**Why TF-IDF was selected:** `TfidfVectorizer` outperformed raw word counts (**+16.67% accuracy**, **+5.95% macro F1**) by down-weighting common question phrasing (e.g., *"what is"*, *"explain"*) and giving higher weight to discriminative difficulty cues (e.g., *"define"* vs. *"compare"* vs. *"prove"* / *"derive"*). The winning model and vectorizer are serialized to `models/` using `joblib` for inference in Flask.

---

## Project Structure

```text
AI_Study_Pal_Project/
├── data/
│   ├── study_data.csv               # Raw study paragraphs
│   ├── quiz_data.csv                # Raw quiz questions with difficulty labels
│   ├── study_data_clean.csv         # Cleaned study dataset
│   └── quiz_data_clean.csv          # Cleaned & expanded quiz dataset
├── models/
│   ├── quiz_clf.joblib              # Saved Logistic Regression classifier
│   └── vectorizer.joblib            # Saved TF-IDF vectorizer
├── notebooks/
│   ├── 01_Data_Setup.ipynb          # Data loading, EDA, deduplication, and saving
│   ├── 02_Text_Preprocessing.ipynb  # Text cleaning, tokenization, stopword removal
│   ├── 03_Quiz_ML.ipynb             # Vectorization, model comparison, serialization
│   ├── 04_NLP_Tips_Summary.ipynb    # Keyword extraction and extractive summarization
│   ├── 05_Model_Save_and_API.ipynb  # Inference wrapper functions and helper.py export
│   └── 06_Flask_Integration.ipynb   # Flask UI generation and automated route testing
├── templates/
│   └── index.html                   # Frontend web form and results display
├── app.py                           # Flask web server entry point
├── helper.py                        # Core NLP and ML inference utilities
├── requirements.txt                 # Python dependencies
└── README.md
```

---

## Getting Started

### 1. Clone the Repository
```bash
git clone [https://github.com/chgupta-20/AI-Study-Pal.git](https://github.com/chgupta-20/AI-Study-Pal.git)
cd AI-Study-Pal
```
*(Replace `AI-Study-Pal` with your exact repository name if different.)*

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Download Required NLTK Resources (First Run Only)
```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords')"
```

### 4. Run the Web Application
```bash
python app.py
```
Open your browser and navigate to **`http://127.0.0.1:5000/`**.

---

## How to Use

1. Select a **Subject** from the dropdown menu (e.g., `Machine Learning`).
2. Enter your planned **Study Hours** (e.g., `3`).
3. *(Optional)* Enter any **Custom Quiz Question** (e.g., *"Derive the gradient of binary cross-entropy loss"*) to test the ML difficulty predictor.
4. Click **Generate Study Guide** to view your study plan, top-keyword study tip, extractive summary, a random practice question, and predicted difficulty levels.

---

## Future Improvements

- **Cross-Validation & Larger Dataset:** Expand `quiz_data.csv` and evaluate with 5-fold `StratifiedKFold` cross-validation alongside n-gram features (`ngram_range=(1, 2)`).
- **Automated Testing:** Add a `pytest` suite covering preprocessing utilities, ML inference, and Flask routes.
- **Cloud Deployment:** Deploy the Flask application to Render or PythonAnywhere using `gunicorn` for a live interactive demo.

---

## Author

**Chaitanya Gupta**  
GitHub: [@chgupta-20](https://github.com/chgupta-20)