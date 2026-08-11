"""
SentiScan model API — serves the trained BiLSTM + GloVe sentiment model as JSON.

One endpoint:
  POST /predict   body: {"text": "your review"}   ->  {label, confidence, prob_positive, score, explanation}
  GET  /          simple health check

The website (v0/Next.js) calls /predict and displays the result.
"""
import os
import sys
import json

import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# this file lives in api/, so the model + code are one level up (repo root)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from tokenizer import Vocab
from model import BiLSTMClassifier
from preprocess import clean_text

ART = os.path.join(ROOT, "artifacts")

# ----- load model once at startup -----
cfg = json.load(open(os.path.join(ART, "config_glove.json")))
vocab = Vocab.load(os.path.join(ART, "vocab.json"))
model = BiLSTMClassifier(len(vocab), cfg["embed_dim"], cfg["hidden_dim"],
                         cfg["num_layers"], cfg["dropout"])
model.load_state_dict(torch.load(os.path.join(ART, "model_glove.pt"), map_location="cpu"))
model.eval()
MAX_LEN = cfg["max_len"]

app = FastAPI(title="SentiScan API")

# allow the website (any origin) to call this API from the browser
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # for production, replace * with your site's URL
    allow_methods=["POST", "GET", "OPTIONS"],
    allow_headers=["*"],
)


class ReviewIn(BaseModel):
    text: str


def explain(label, confidence):
    strength = ("very confident" if confidence >= 85 else
                "fairly confident" if confidence >= 70 else
                "somewhat confident" if confidence >= 60 else
                "not very confident")
    return f"The model is {strength} this review is {label.lower()}."


@app.get("/")
def health():
    return {"status": "ok", "model": "BiLSTM + GloVe", "message": "POST /predict with {\"text\": \"...\"}"}


@app.post("/predict")
def predict(item: ReviewIn):
    text = item.text or ""
    if not text.strip():
        return {"label": "Unclear", "confidence": 0, "prob_positive": 0.5,
                "score": 0.5, "explanation": "Enter a review to analyze."}
    ids = vocab.encode(clean_text(text), MAX_LEN) or [1]
    x = torch.tensor([ids], dtype=torch.long)
    lengths = torch.tensor([len(ids)], dtype=torch.long)
    with torch.no_grad():
        prob = torch.sigmoid(model(x, lengths)).item()
    label = "Positive" if prob > 0.5 else "Negative"
    confidence = round((prob if label == "Positive" else 1 - prob) * 100)
    return {
        "label": label,
        "confidence": confidence,           # 0-100
        "prob_positive": round(prob, 4),    # raw probability
        "score": round(prob, 4),            # 0..1 for a gauge (1 = positive)
        "explanation": explain(label, confidence),
    }
