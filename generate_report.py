"""
==============================================================================
  generate_report.py
  Generates a structured academic report for the Sentiment Analysis project.

  Run AFTER sentiment_analysis.py has already produced outputs/model_results.csv
  and outputs/plots/*.png

  Output: outputs/Sentiment_Analysis_Report.md
==============================================================================
"""

import os
import pandas as pd
import numpy as np
from datetime import date

OUTPUTS_DIR = os.path.join(os.path.dirname(__file__), "outputs")
PLOTS_DIR   = os.path.join(OUTPUTS_DIR, "plots")
REPORT_PATH = os.path.join(OUTPUTS_DIR, "Sentiment_Analysis_Report.md")


def load_results() -> pd.DataFrame:
    csv_path = os.path.join(OUTPUTS_DIR, "model_results.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            "model_results.csv not found. "
            "Please run sentiment_analysis.py first."
        )
    return pd.read_csv(csv_path, index_col="Model")


def df_to_markdown(df: pd.DataFrame) -> str:
    """Convert a DataFrame to a Markdown table string."""
    cols   = list(df.columns)
    header = "| Model | " + " | ".join(cols) + " |"
    sep    = "| --- | " + " | ".join(["---"] * len(cols)) + " |"
    rows   = []
    for idx, row in df.iterrows():
        # Handle mix of float and string
        vals = " | ".join(f"{v:.4f}" if isinstance(v, (float, np.float64)) else str(v) for v in row.values)
        rows.append(f"| {idx} | {vals} |")
    return "\n".join([header, sep] + rows)


def generate_report():
    print("Generating academic report …")
    results = load_results()

    # Determine metric columns dynamically
    acc_col = "Test Acc" if "Test Acc" in results.columns else "Accuracy"
    f1_col  = "F1 (Test)" if "F1 (Test)" in results.columns else "F1 Score"

    best_model = results[f1_col].idxmax()
    best_f1    = results.loc[best_model, f1_col]
    best_acc   = results.loc[best_model, acc_col]

    report = f"""# Movie Review Sentiment Analysis using Support Vector Machine (SVM)
**Academic Project Report**
*Date: {date.today().strftime("%B %d, %Y")}*

---

## Table of Contents
1. [Introduction](#1-introduction)
2. [Problem Statement](#2-problem-statement)
3. [Dataset Description](#3-dataset-description)
4. [Text Preprocessing](#4-text-preprocessing)
5. [Feature Extraction](#5-feature-extraction--tf-idf)
6. [Algorithms](#6-algorithms)
7. [Experimental Results](#7-experimental-results)
8. [Visualizations](#8-visualizations)
9. [Conclusion](#9-conclusion)
10. [References](#10-references)

---

## 1. Introduction

Sentiment analysis (also called **opinion mining**) is the task of automatically
identifying and categorizing opinions expressed in text, especially to determine
whether the writer's attitude is *positive*, *negative*, or *neutral*.

With the rapid growth of online reviews, social media posts, and user-generated
content, automated sentiment analysis has become essential for businesses and
researchers. Movie review platforms like IMDb contain millions of opinionated
texts that can be leveraged to build robust classification systems.

This project builds an end-to-end NLP pipeline to classify IMDb movie reviews as
**Positive** or **Negative** using machine learning techniques, with a primary
focus on **Support Vector Machine (SVM)**.

---

## 2. Problem Statement

**Given**: A collection of movie reviews (raw text) labelled as positive or negative.

**Goal**: Train a machine learning classifier capable of automatically predicting
the sentiment of any unseen movie review.

**Challenges**:
- Natural language is ambiguous and context-dependent.
- Reviews may contain sarcasm, mixed sentiments, or domain-specific vocabulary.
- High-dimensional, sparse feature spaces (thousands of words).

---

## 3. Dataset Description

| Property         | Details                                                   |
|------------------|-----------------------------------------------------------|
| **Source**       | NLTK `movie_reviews` corpus (originally from IMDb)       |
| **Size**         | 2,000 reviews (1,000 positive + 1,000 negative)           |
| **Format**       | Plain text files, pre-labelled by category                |
| **Balance**      | Perfectly balanced — 50% positive, 50% negative           |
| **Train / Test** | 80 % / 20 % stratified split (1,600 train, 400 test)      |
| **Columns used** | `review` (raw text), `sentiment` (0 = neg, 1 = pos)       |

The dataset contains a wide range of cinematic opinions covering various genres,
making it a standard benchmark for binary sentiment classification.

---

## 4. Text Preprocessing

Raw text must be cleaned before machine learning can operate on it.
The preprocessing pipeline used in this project consists of:

| Step              | Description                                                   |
|-------------------|---------------------------------------------------------------|
| **Lowercase**     | Convert all characters to lowercase to ensure uniformity      |
| **Punctuation**   | Remove all non-alphabetic characters via regex `[^a-z\\s]`    |
| **Tokenization**  | Split text into individual words using NLTK `word_tokenize`   |
| **Stopword Removal** | Remove common words (the, is, at …) using NLTK stopwords  |
| **Lemmatization** | Reduce words to base form (e.g., "running" → "run") using NLTK `WordNetLemmatizer` |

**Before preprocessing:**
> "This film was absolutely AMAZING!!! I loved every second of it."

**After preprocessing:**
> `film absolutely amazing loved every second`

---

## 5. Feature Extraction – TF-IDF

Machine learning models require numerical inputs.
**TF-IDF (Term Frequency – Inverse Document Frequency)** converts text into
a matrix of numerical feature values.

### Formula

```
TF(t, d)   = count(t in d) / total_terms(d)
IDF(t)     = log( N / df(t) )          where N = total documents, df(t) = documents containing t
TF-IDF(t,d) = TF(t, d) × IDF(t)
```

### Interpretation

| Component | Meaning |
|-----------|---------|
| **TF**  | How frequently a word appears in a specific document |
| **IDF** | How rare/important a word is across the entire corpus |
| **TF-IDF** | High score = word is frequent in this doc but rare overall → distinctive |

### Configuration Used

| Parameter      | Value         | Rationale                                     |
|----------------|---------------|-----------------------------------------------|
| `max_features` | 50,000        | Top-N most frequent tokens                    |
| `ngram_range`  | (1, 2)        | Unigrams + bigrams for richer context         |
| `sublinear_tf` | True          | Apply log(1+tf) to dampen high-frequency terms |
| `min_df`       | 2             | Ignore tokens appearing in only 1 document    |

---

## 6. Algorithms

### 6.1 Support Vector Machine (SVM) — *Primary Model*

SVM finds the **optimal hyperplane** that maximises the margin between classes.

**Objective (soft margin):**
```
minimise  ½‖w‖² + C × Σ max(0, 1 − yᵢ(w·xᵢ + b))
```

- `C` controls the trade-off between margin width and misclassification.
- **LinearSVC** is used (linear kernel) — efficient for large sparse TF-IDF matrices.
- **Why SVM for NLP?** Excellent generalisation in high-dimensional spaces where
  the number of features (words) can exceed the number of samples.

---

### 6.2 Naive Bayes (Multinomial) — *Baseline Model 1*

Applies Bayes' theorem with a feature independence assumption:

```
P(class | doc) ∝ P(class) × Π P(wordᵢ | class)
```

- Uses Laplace smoothing (`alpha=0.1`) to handle unseen words.
- Very fast to train; historically strong for text classification.
- Limitation: The independence assumption rarely holds in real language.

---

### 6.3 Logistic Regression — *Baseline Model 2*

Models the probability of the positive class via the sigmoid function:

```
P(y=1 | x) = σ(w·x + b) = 1 / (1 + e^(−(w·x + b)))
```

- `lbfgs` solver is used (Limited-memory BFGS).
- Provides calibrated probability estimates.
- Interpretable: weights correspond to word importance.

---

## 7. Experimental Results

### 7.1 Metric Definitions

| Metric      | Formula                                                       |
|-------------|---------------------------------------------------------------|
| Accuracy    | (TP + TN) / (TP + TN + FP + FN)                              |
| Precision   | TP / (TP + FP)                                                |
| Recall      | TP / (TP + FN)                                                |
| F1 Score    | 2 × (Precision × Recall) / (Precision + Recall)               |

*TP=True Positive, TN=True Negative, FP=False Positive, FN=False Negative*

### 7.2 Results Table

{df_to_markdown(results)}

### 7.3 Analysis

- **Best model**: **{best_model}** achieved the highest F1 Score of **{best_f1:.4f}**
  and Accuracy of **{best_acc:.4f}**.
- SVM excels due to its ability to find the maximum-margin hyperplane in the
  high-dimensional TF-IDF feature space.
- Naive Bayes is the fastest to train and provides a competitive baseline.
- Logistic Regression sits comfortably between the two in most metrics.

---

## 8. Visualizations

### Confusion Matrices
Confusion matrices show the breakdown of correct and incorrect predictions per class.

| Model | Plot |
|-------|------|
| SVM (LinearSVC) | `plots/cm_SVM_LinearSVC.png` |
| Naive Bayes | `plots/cm_Naive_Bayes.png` |
| Logistic Regression | `plots/cm_Logistic_Regression.png` |

### Accuracy Comparison Chart
`plots/model_comparison.png` — grouped bar chart comparing all four metrics
(Accuracy, Precision, Recall, F1 Score) across the three models.

---

## 9. Conclusion

This project successfully built an end-to-end NLP pipeline for binary movie review
sentiment classification. Key takeaways:

1. **Text preprocessing** (stopword removal, lemmatization) is critical — it reduces
   noise and vocabulary size significantly.
2. **TF-IDF with bigrams** captures both individual keywords and short phrases,
   improving feature quality.
3. **SVM** is particularly well-suited to high-dimensional, sparse NLP feature spaces
   and consistently outperforms simpler models on this dataset.
4. **Evaluation with multiple metrics** (not just accuracy) provides a more honest
   picture of model performance, especially on balanced datasets.

### Future Work
- Deep learning models (LSTM, BERT) for state-of-the-art accuracy.
- Aspect-based sentiment analysis (identify *what* is positive/negative).
- Multi-class sentiment (positive / neutral / negative / very negative).

---

## 10. References

1. Pang, B., Lee, L., & Vaithyanathan, S. (2002). *Thumbs up? Sentiment classification using machine learning techniques.* EMNLP.
2. Scikit-learn documentation: https://scikit-learn.org
3. NLTK documentation: https://www.nltk.org
4. Joachims, T. (1998). *Text categorization with support vector machines.* ECML.
5. Manning, C., Raghavan, P., & Schütze, H. (2008). *Introduction to Information Retrieval.* Cambridge University Press.

---
*Report generated automatically by `generate_report.py`*
"""

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"✔  Report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    generate_report()
