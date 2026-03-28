"""
==============================================================================
  bert_sentiment.py
  State-of-the-Art BERT-SVM Hybrid Sentiment Analysis
  
  Architecture:
  1. DistilBERT : Extracts 768-dimensional semantic embeddings (CLStoken).
  2. LinearSVC  : High-performance SVM classifier trained on BERT vectors.
==============================================================================
"""

import os
import sys
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

from transformers import DistilBertTokenizer, DistilBertModel
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from nltk.corpus import movie_reviews
import nltk

# Ensure NLTK data
try:
    nltk.data.find("corpora/movie_reviews")
except LookupError:
    nltk.download("movie_reviews", quiet=True)

# Device configuration (CPU for compatibility, GPU if available)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# ─── 1. Load Data ─────────────────────────────────────────────────────────────

def load_data():
    print("[1] Loading NLTK Movie Reviews …")
    reviews, labels = [], []
    for category in movie_reviews.categories():
        label = 1 if category == "pos" else 0
        for fileid in movie_reviews.fileids(category):
            reviews.append(movie_reviews.raw(fileid))
            labels.append(label)
    df = pd.DataFrame({"text": reviews, "label": labels})
    return df.sample(frac=1, random_state=42).reset_index(drop=True)

# ─── 2. BERT Feature Extraction ───────────────────────────────────────────────

def extract_bert_features(texts, model_name="distilbert-base-uncased", batch_size=16):
    print(f"[2] Extracting BERT embeddings (Mean Pooling) using {model_name} …")
    tokenizer = DistilBertTokenizer.from_pretrained(model_name)
    model = DistilBertModel.from_pretrained(model_name).to(DEVICE)
    model.eval()

    embeddings = []
    for i in tqdm(range(0, len(texts), batch_size)):
        batch_texts = texts[i:i + batch_size]
        inputs = tokenizer(batch_texts, padding=True, truncation=True, max_length=512, return_tensors="pt").to(DEVICE)
        
        with torch.no_grad():
            outputs = model(**inputs)
            # Use mean pooling of all tokens for better representation
            mask = inputs['attention_mask'].unsqueeze(-1)
            token_embeddings = outputs.last_hidden_state
            sum_embeddings = torch.sum(token_embeddings * mask, 1)
            sum_mask = torch.clamp(mask.sum(1), min=1e-9)
            mean_pooled = (sum_embeddings / sum_mask).cpu().numpy()
            embeddings.append(mean_pooled)
            
    return np.vstack(embeddings)

# ─── 3. Main Pipeline ─────────────────────────────────────────────────────────

def main():
    df = load_data()
    X_text = df["text"].tolist()
    y = df["label"].values

    X_bert = extract_bert_features(X_text)
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_bert, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print("\n[3] Tuning SVM on BERT features (GridSearchCV) …")
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    from sklearn.model_selection import GridSearchCV
    
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svm', LinearSVC(max_iter=10000, random_state=42))
    ])
    
    param_grid = {"svm__C": [0.01, 0.1, 1, 10]}
    grid = GridSearchCV(pipeline, param_grid, cv=5, scoring='f1')
    grid.fit(X_train, y_train)
    
    best_model = grid.best_estimator_
    y_pred = best_model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    print("\n" + "="*50)
    print(f"  BERT-SVM OPTIMIZED ACCURACY: {acc:.4f}")
    print(f"  BERT-SVM OPTIMIZED F1 SCORE: {f1:.4f}")
    print(f"  Best C parameter: {grid.best_params_['svm__C']}")
    print("="*50)
    
    # Save Results
    results_path = os.path.join("outputs", "model_results.csv")
    if os.path.exists(results_path):
        results_df = pd.read_csv(results_path, index_col="Model")
    else:
        results_df = pd.DataFrame()
        
    results_df.loc["BERT-SVM Hybrid", "Accuracy"] = round(acc, 4)
    results_df.loc["BERT-SVM Hybrid", "F1 Score"] = round(f1, 4)
    results_df.to_csv(results_path)
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens")
    plt.title("BERT-SVM Hybrid Confusion Matrix")
    plt.savefig(os.path.join("outputs", "plots", "cm_bert_svm.png"), dpi=150)
    plt.close()
    
    print(f"\n✔ BERT Results saved to {results_path}")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback
        traceback.print_exc()
        sys.exit(1)
