"""
==============================================================================
  Movie Review Sentiment Analysis using Support Vector Machine (SVM)
  Author  : NLP Project
  Date    : 2026-03-23
  Dataset : IMDb Movie Reviews (via NLTK corpus)
==============================================================================

This project classifies movie reviews as Positive or Negative using:
  - Text Preprocessing  : lowercase, punctuation removal, stopwords, lemmatization
  - Feature Extraction  : TF-IDF Vectorization
  - Models              : SVM (primary), Naive Bayes, Logistic Regression
  - Evaluation          : Accuracy, Precision, Recall, F1-Score, Confusion Matrix
  - Visualization       : Confusion matrix heatmaps, accuracy comparison bar chart
  - Custom Prediction   : User can input any review for real-time prediction

TF-IDF (Term Frequency – Inverse Document Frequency):
  - TF(t,d)  = (# of times term t appears in document d) / (total terms in d)
  - IDF(t)   = log(N / df(t)) where N = total docs, df(t) = docs containing t
  - TF-IDF   = TF × IDF  →  high weight for important, distinctive words
"""

# ─── Standard / Third-Party Imports ──────────────────────────────────────────
import os
import sys
import re
import warnings
import textwrap

import numpy  as np
import pandas as pd
import matplotlib.pyplot  as plt
import seaborn as sns

from sklearn.model_selection  import train_test_split, learning_curve
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline         import Pipeline, FeatureUnion
from sklearn.svm              import LinearSVC
from sklearn.naive_bayes      import MultinomialNB
from sklearn.linear_model     import LogisticRegression
from sklearn.ensemble        import StackingClassifier
from sklearn.metrics          import (accuracy_score, precision_score,
                                      recall_score, f1_score,
                                      confusion_matrix)

warnings.filterwarnings("ignore")

# ─── NLTK Setup ───────────────────────────────────────────────────────────────
import nltk
for pkg in ("movie_reviews", "stopwords", "wordnet", "punkt", "punkt_tab"):
    try:
        nltk.data.find(f"corpora/{pkg}" if pkg not in ("punkt","punkt_tab") else f"tokenizers/{pkg}")
    except LookupError:
        nltk.download(pkg, quiet=True)

from nltk.corpus    import movie_reviews, stopwords
from nltk.stem      import WordNetLemmatizer
from nltk.tokenize  import word_tokenize

# ─── Paths ────────────────────────────────────────────────────────────────────
PLOTS_DIR = os.path.join(os.path.dirname(__file__), "outputs", "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

# ══════════════════════════════════════════════════════════════════════════════
#   1. DATA LOADING & PREPROCESSING (Maintained)
# ══════════════════════════════════════════════════════════════════════════════

def load_imdb_dataset() -> pd.DataFrame:
    reviews, labels = [], []
    for category in movie_reviews.categories():
        label = 1 if category == "pos" else 0
        for fileid in movie_reviews.fileids(category):
            text = movie_reviews.raw(fileid)
            reviews.append(text)
            labels.append(label)
    return pd.DataFrame({"review": reviews, "sentiment": labels}).sample(frac=1, random_state=42).reset_index(drop=True)

STOP_WORDS = set(stopwords.words("english"))
NEGATION_WORDS = {"not", "no", "never", "none", "neither", "nor", "hardly", "scarcely", "barely"}
STOP_WORDS = STOP_WORDS - NEGATION_WORDS
LEMMATIZER = WordNetLemmatizer()

def preprocess_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = word_tokenize(text)
    refined = []
    skip_next = False
    for i in range(len(tokens)):
        if skip_next:
            skip_next = False; continue
        word = tokens[i]
        if word in NEGATION_WORDS and i + 1 < len(tokens):
            refined.append(f"not_{tokens[i+1]}")
            skip_next = True
        else:
            refined.append(LEMMATIZER.lemmatize(word))
    return " ".join([w for w in refined if w not in STOP_WORDS and len(w) > 1])

def preprocess_dataset(df: pd.DataFrame) -> pd.DataFrame:
    print("\n[1] Preprocessing text …")
    df = df.copy()
    df["clean_review"] = df["review"].apply(preprocess_text)
    return df

# ══════════════════════════════════════════════════════════════════════════════
#   2. FEATURE EXTRACTION
# ══════════════════════════════════════════════════════════════════════════════

def get_feature_pipeline():
    word_tfidf = TfidfVectorizer(ngram_range=(1, 3), max_features=80_000, sublinear_tf=True, min_df=2)
    char_tfidf = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 6), max_features=40_000, sublinear_tf=True)
    return FeatureUnion([('word', word_tfidf), ('char', char_tfidf)])

# ══════════════════════════════════════════════════════════════════════════════
#   3. MODEL TRAINING
# ══════════════════════════════════════════════════════════════════════════════

def train_models(X_train, y_train):
    print("\n[2] Training Stacking Pipeline …")
    base_models = [
        ('svm', LinearSVC(C=1.0, max_iter=10000, random_state=42)),
        ('nb', MultinomialNB(alpha=0.1)),
        ('lr', LogisticRegression(C=10, max_iter=2000, random_state=42))
    ]
    stack = StackingClassifier(estimators=base_models, final_estimator=LogisticRegression(), cv=5, n_jobs=-1)
    stack.fit(X_train, y_train)
    
    # Return as dict for evaluation
    trained = {name: model.fit(X_train, y_train) for name, model in base_models}
    trained["Stacking Ensemble"] = stack
    return trained

# ══════════════════════════════════════════════════════════════════════════════
#   4. EVALUATION & OVERFITTING ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_models(trained_models: dict, X_train, y_train, X_test, y_test) -> pd.DataFrame:
    """Evaluate both Train and Test scores to detect overfitting."""
    print("\n[3] Evaluating Train vs Test performance …")
    results = []
    for name, model in trained_models.items():
        # Predict on both sets
        y_train_pred = model.predict(X_train)
        y_test_pred  = model.predict(X_test)
        
        train_acc = accuracy_score(y_train, y_train_pred)
        test_acc  = accuracy_score(y_test, y_test_pred)
        gap       = train_acc - test_acc
        
        # Diagnostic
        status = "Overfitting" if gap > 0.05 else "Bona fide"
        if train_acc < 0.8: status = "Underfitting"

        results.append({
            "Model": name,
            "Train Acc": round(train_acc, 4),
            "Test Acc":  round(test_acc, 4),
            "Gap (%)":   round(gap * 100, 2),
            "F1 (Test)": round(f1_score(y_test, y_test_pred), 4),
            "Diagnosis": status
        })
    return pd.DataFrame(results).set_index("Model")

def plot_learning_curves(model, X, y, save_path):
    """Generate Learning Curves to see bias-variance trade-off."""
    print(f"   • Generating learning curves …")
    train_sizes, train_scores, test_scores = learning_curve(
        model, X, y, cv=5, n_jobs=-1, train_sizes=np.linspace(0.1, 1.0, 5), scoring='accuracy'
    )
    
    train_mean = np.mean(train_scores, axis=1)
    test_mean  = np.mean(test_scores, axis=1)

    plt.figure(figsize=(8, 5))
    plt.plot(train_sizes, train_mean, 'o-', color="r", label="Training Score")
    plt.plot(train_sizes, test_mean, 'o-', color="g", label="Cross-validation Score")
    plt.title("Learning Curves (Stacking Ensemble)")
    plt.xlabel("Training Examples")
    plt.ylabel("Accuracy Score")
    plt.legend(loc="best")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

def main():
    df = load_imdb_dataset()
    df = preprocess_dataset(df)
    
    X_train_t, X_test_t, y_train, y_test = train_test_split(
        df["clean_review"], df["sentiment"], test_size=0.2, random_state=42, stratify=df["sentiment"]
    )
    
    union = get_feature_pipeline()
    X_train = union.fit_transform(X_train_t)
    X_test  = union.transform(X_test_t)
    
    trained_models = train_models(X_train, y_train)
    results_df = evaluate_models(trained_models, X_train, y_train, X_test, y_test)
    
    # Analyze Overfitting
    print("\n" + "="*70)
    print("  OVERFITTING / UNDERFITTING DIAGNOSTIC")
    print("="*70)
    print(results_df.to_string())
    print("="*70)
    
    # Save results
    results_df.to_csv(os.path.join(os.path.dirname(__file__), "outputs", "model_results.csv"))
    
    # Plot Learning Curves for the stacking ensemble
    plot_learning_curves(trained_models["Stacking Ensemble"], X_train, y_train, os.path.join(PLOTS_DIR, "learning_curves.png"))
    
    # Generate Confusion Matrix for final model
    y_pred = trained_models["Stacking Ensemble"].predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Final Stacking Ensemble CM")
    plt.savefig(os.path.join(PLOTS_DIR, "cm_final.png"), dpi=150)
    plt.close()
    
    # Save model and feature pipeline for the web app
    import joblib
    model_export = {
        "model": trained_models["Stacking Ensemble"],
        "union": union
    }
    joblib.dump(model_export, "sentiment_model.pkl")
    print("\n✔ Model and FeatureUnion saved to 'sentiment_model.pkl'")

if __name__ == "__main__":
    main()
