"""Evaluate a trained model on a chosen split. Prints full metric suite."""
import os, json, argparse
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, roc_auc_score,
                             classification_report)
from tokenizer import Vocab
from dataset import ReviewDataset, collate_pad
from model import BiLSTMClassifier, BiLSTMMaxPool

ART = "/home/claude/sentiment/artifacts"
DATA = "/home/claude/sentiment/data"


def load_model(cfg, vocab, arch, path):
    Model = BiLSTMMaxPool if arch == "maxpool" else BiLSTMClassifier
    m = Model(len(vocab), cfg["embed_dim"], cfg["hidden_dim"],
              cfg["num_layers"], cfg["dropout"])
    m.load_state_dict(torch.load(path, map_location="cpu")); m.eval()
    return m


def predict(model, df, vocab, max_len, bs=128):
    ds = ReviewDataset(df["clean_text"], df["label"], vocab, max_len)
    dl = DataLoader(ds, batch_size=bs, shuffle=False, collate_fn=collate_pad)
    probs, ys = [], []
    with torch.no_grad():
        for x, lengths, y in dl:
            p = torch.sigmoid(model(x, lengths))
            probs.append(p.numpy()); ys.append(y.numpy())
    return np.concatenate(probs), np.concatenate(ys)


def report(y, p, title):
    pred = (p > 0.5).astype(int)
    cm = confusion_matrix(y, pred)
    out = dict(
        accuracy=accuracy_score(y, pred),
        precision=precision_score(y, pred),
        recall=recall_score(y, pred),
        f1=f1_score(y, pred),
        roc_auc=roc_auc_score(y, p),
        confusion_matrix=cm.tolist())
    tn, fp, fn, tp = cm.ravel()
    out["specificity"] = tn / (tn + fp)
    out["sensitivity"] = tp / (tp + fn)
    print(f"\n=== {title} ===")
    for k in ["accuracy", "precision", "recall", "f1", "roc_auc",
              "specificity", "sensitivity"]:
        print(f"  {k:12s}: {out[k]:.4f}")
    print("  confusion_matrix [rows=true neg/pos, cols=pred neg/pos]:")
    print("   ", cm.tolist())
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--arch", default="lstm", choices=["lstm", "maxpool"])
    ap.add_argument("--model_path", default=f"{ART}/model.pt")
    a = ap.parse_args()
    cfg = json.load(open(f"{ART}/config.json"))
    vocab = Vocab.load(f"{ART}/vocab.json")
    df = pd.read_csv(f"{DATA}/{a.split}.csv")
    model = load_model(cfg, vocab, a.arch, a.model_path)
    p, y = predict(model, df, vocab, cfg["max_len"])
    report(y, p, f"{a.arch} on {a.split} ({len(df)} rows)")
