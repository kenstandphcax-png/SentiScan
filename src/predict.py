"""Load the final model + vocab and predict sentiment for raw text.

Shared by error analysis, inference tests, and the Streamlit app so they all use
the exact same preprocessing + model.
"""
import os, json, torch
from tokenizer import Vocab
from model import BiLSTMClassifier, BiLSTMMaxPool
from preprocess import clean_text

ART = os.environ.get("ART_DIR", "/home/claude/sentiment/artifacts")
ARCHES = {"lstm": BiLSTMClassifier, "maxpool": BiLSTMMaxPool}
LABELS = {0: "Negative review", 1: "Positive review"}


class SentimentPredictor:
    def __init__(self, run_name="glove"):
        self.cfg = json.load(open(f"{ART}/config_{run_name}.json"))
        self.vocab = Vocab.load(f"{ART}/vocab.json")
        Model = ARCHES[self.cfg.get("arch", "lstm")]
        self.model = Model(len(self.vocab), self.cfg["embed_dim"],
                           self.cfg["hidden_dim"], self.cfg["num_layers"],
                           self.cfg["dropout"])
        self.model.load_state_dict(
            torch.load(f"{ART}/model_{run_name}.pt", map_location="cpu"))
        self.model.eval()

    def predict(self, text):
        cleaned = clean_text(text)
        ids = self.vocab.encode(cleaned, self.cfg["max_len"]) or [1]
        x = torch.tensor([ids], dtype=torch.long)
        lengths = torch.tensor([len(ids)], dtype=torch.long)
        with torch.no_grad():
            prob = torch.sigmoid(self.model(x, lengths)).item()
        label = int(prob > 0.5)
        confidence = prob if label == 1 else 1 - prob
        return {"label": label, "sentiment": LABELS[label],
                "prob_positive": prob, "confidence": confidence}


if __name__ == "__main__":
    import sys
    p = SentimentPredictor()
    text = " ".join(sys.argv[1:]) or "This product is fantastic, works perfectly!"
    print(text, "->", p.predict(text))
