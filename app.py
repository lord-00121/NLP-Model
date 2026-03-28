import os
import joblib
import re
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords
import nltk

# Ensure NLTK for the API
for pkg in ("stopwords", "wordnet", "punkt", "punkt_tab"):
    try:
        nltk.data.find(f"corpora/{pkg}" if pkg not in ("punkt","punkt_tab") else f"tokenizers/{pkg}")
    except LookupError:
        nltk.download(pkg, quiet=True)

from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

app = FastAPI(title="Sentiment Analysis API")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Static Files ─────────────────────────────────────────────────────────────
# This allows serving index.html, style.css, script.js
@app.get("/")
async def read_index():
    return FileResponse("index.html")

app.mount("/static", StaticFiles(directory="."), name="static")
# Note: In index.html, we should ideally point to /static/style.css 
# but since they are in the same dir as index.html, FileResponse and relative paths might work.
# However, to be safe, I'll mount the current directory.

# ─── Load Model ───────────────────────────────────────────────────────────────
MODEL_PATH = "sentiment_model.pkl"
if not os.path.exists(MODEL_PATH):
    raise RuntimeError(f"Model file {MODEL_PATH} not found. Run sentiment_analysis.py first.")

data = joblib.load(MODEL_PATH)
model = data["model"]
union = data["union"]

# ─── Preprocessing Utilities ──────────────────────────────────────────────────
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

# ─── Models ───────────────────────────────────────────────────────────────────
class ReviewRequest(BaseModel):
    review: str

class PredictionResponse(BaseModel):
    sentiment: str
    confidence: float
    label: str  # POSITIVE, NEGATIVE, NEUTRAL

# ─── Endpoints ────────────────────────────────────────────────────────────────
@app.post("/predict", response_model=PredictionResponse)
async def predict(request: ReviewRequest):
    if not request.review.strip():
        raise HTTPException(status_code=400, detail="Empty review")
    
    clean_text = preprocess_text(request.review)
    features = union.transform([clean_text])
    
    # LinearSVC doesn't have predict_proba by default.
    # We use decision_function to estimate confidence and "neutral" zone.
    score = model.decision_function(features)[0]
    
    # Neutral threshold: scores between -0.4 and 0.4 are considered neutral
    if -0.4 <= score <= 0.4:
        sentiment = "Neutral"
        label = "NEUTRAL"
    elif score > 0.15:
        sentiment = "Positive"
        label = "POSITIVE"
    else:
        sentiment = "Negative"
        label = "NEGATIVE"
    
    # Normalize score for a pseudo-confidence (sigmoid-like)
    confidence = abs(score) / (1 + abs(score))
    
    return {
        "sentiment": sentiment,
        "confidence": round(confidence, 4),
        "label": label
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
