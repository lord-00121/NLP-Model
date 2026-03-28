# Movie Review Sentiment Analysis

A complete NLP project that classifies IMDb movie reviews as **Positive** or **Negative** using **Support Vector Machine (SVM)**, with Naive Bayes and Logistic Regression for comparison.

## Project Structure

```
NLP_MODEL/
├── sentiment_analysis.py   # Main script – full pipeline
├── generate_report.py      # Generates the academic report
├── requirements.txt        # Python package dependencies
├── outputs/
│   ├── model_results.csv   # Evaluation metrics table
│   ├── Sentiment_Analysis_Report.md
│   └── plots/
│       ├── cm_SVM_LinearSVC.png
│       ├── cm_Naive_Bayes.png
│       ├── cm_Logistic_Regression.png
│       └── model_comparison.png
```

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the sentiment analysis
```bash
python sentiment_analysis.py
```
- Downloads & preprocesses the IMDb dataset automatically (via NLTK).
- Trains SVM, Naive Bayes, and Logistic Regression models.
- Prints evaluation results and confusion matrices.
- Saves plots to `outputs/plots/`.
- Enters interactive mode for custom review prediction.

### 3. Generate the academic report
```bash
python generate_report.py
```
- Reads `outputs/model_results.csv` (produced in step 2).
- Writes `outputs/Sentiment_Analysis_Report.md`.

## Pipeline Overview

| Step | Description |
|------|-------------|
| **1. Dataset** | NLTK `movie_reviews` corpus – 2,000 labeled reviews |
| **2. Preprocessing** | Lowercase → Punctuation removal → Stopwords → Tokenization → Lemmatization |
| **3. Feature Extraction** | TF-IDF with unigrams + bigrams (`max_features=50,000`) |
| **4. Train/Test Split** | 80 % train / 20 % test (stratified) |
| **5. Models** | SVM (primary), Naive Bayes, Logistic Regression |
| **6. Evaluation** | Accuracy, Precision, Recall, F1 Score, Confusion Matrix |
| **7. Visualizations** | Confusion matrix heatmaps + accuracy comparison bar chart |

## Requirements

- Python 3.8+
- scikit-learn, pandas, numpy, matplotlib, seaborn, nltk
