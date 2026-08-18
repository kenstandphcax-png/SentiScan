"""Reproducible robustness and fairness audit for the final classifier.

[Shazid contribution]
This audit goes beyond one overall accuracy number. It measures performance by
product category and review length, reports uncertainty, and exports errors for
manual inspection of label-text mismatch, negation and mixed sentiment.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from evaluate import ART, DATA, load_model, predict
from tokenizer import Vocab


def safe_auc(y, p):
    """Return ROC-AUC when a group contains both labels."""
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None


def metrics(frame):
    y = frame["label"].to_numpy()
    p = frame["prob_positive"].to_numpy()
    pred = (p > 0.5).astype(int)
    return {
        "rows": int(len(frame)),
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
        "roc_auc": None if safe_auc(y, p) is None else round(safe_auc(y, p), 4),
        "mean_confidence": round(float(np.maximum(p, 1 - p).mean()), 4),
    }


def grouped_metrics(frame, column):
    return {str(name): metrics(group) for name, group in frame.groupby(column)}


def main(split="test", run_name="glove", output_dir=None):
    cfg = json.load(open(ART / f"config_{run_name}.json"))
    vocab = Vocab.load(ART / "vocab.json")
    frame = pd.read_csv(DATA / f"{split}.csv").copy()
    model = load_model(cfg, vocab, cfg.get("arch", "lstm"),
                       ART / f"model_{run_name}.pt")
    probabilities, labels = predict(model, frame, vocab, cfg["max_len"])
    frame["label"] = labels.astype(int)
    frame["prob_positive"] = probabilities
    frame["prediction"] = (probabilities > 0.5).astype(int)
    frame["correct"] = frame["prediction"] == frame["label"]
    frame["word_count"] = frame["clean_text"].fillna("").str.split().str.len()
    frame["length_band"] = pd.cut(
        frame["word_count"], bins=[0, 25, 100, np.inf],
        labels=["short (2-25)", "medium (26-100)", "long (101+)"])

    report = {
        "purpose": "Identify performance gaps rather than assuming aggregate accuracy is uniform.",
        "split": split,
        "model": run_name,
        "overall": metrics(frame),
        "by_category": grouped_metrics(frame, "category"),
        "by_review_length": grouped_metrics(frame, "length_band"),
        "limitations": [
            "Dataset labels come from star ratings, so text and label can disagree.",
            "The binary model has no neutral or mixed-sentiment class.",
            "Category and length checks do not establish demographic fairness because the dataset contains no demographic attributes.",
            "Confidence is not a guarantee of correctness and has not been calibrated.",
        ],
    }

    out = Path(output_dir) if output_dir else ART / "audit"
    out.mkdir(parents=True, exist_ok=True)
    (out / "audit_report.json").write_text(json.dumps(report, indent=2))
    error_columns = ["category", "rating", "label", "prediction",
                     "prob_positive", "word_count", "review_text"]
    frame.loc[~frame["correct"], error_columns].sort_values(
        "prob_positive").to_csv(out / "misclassified_reviews.csv", index=False)
    print(json.dumps(report, indent=2))
    print(f"\nSaved audit outputs to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--run_name", default="glove")
    parser.add_argument("--output_dir", default=None)
    args = parser.parse_args()
    main(args.split, args.run_name, args.output_dir)
