"""Exploratory data analysis on the cleaned dataset. Saves figures + prints stats."""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG = "/home/claude/sentiment/figures"
os.makedirs(FIG, exist_ok=True)

df = pd.read_csv("/home/claude/sentiment/data/clean.csv")
df["n_words"] = df["clean_text"].astype(str).str.split().apply(len)

print("Rows:", len(df))
print("\nClass balance:\n", df["sentiment"].value_counts())
print("\nBy category x sentiment:\n", pd.crosstab(df["category"], df["sentiment"]))
print("\nWord-length percentiles:")
print(df["n_words"].describe(percentiles=[.5, .75, .9, .95, .99]).round(1))

# Fig 1: class distribution
fig, ax = plt.subplots(figsize=(5, 4))
df["sentiment"].value_counts().plot.bar(ax=ax, color=["#d55e5e", "#5e9dd5"])
ax.set_title("Class distribution"); ax.set_ylabel("reviews"); plt.xticks(rotation=0)
plt.tight_layout(); plt.savefig(f"{FIG}/class_distribution.png", dpi=110); plt.close()

# Fig 2: review length distribution (clip tail for readability)
fig, ax = plt.subplots(figsize=(6, 4))
ax.hist(df["n_words"].clip(upper=600), bins=50, color="#5e9dd5")
ax.axvline(df["n_words"].quantile(.95), color="red", ls="--",
           label=f"95th pct = {int(df['n_words'].quantile(.95))} words")
ax.set_title("Review length (words, clipped at 600)")
ax.set_xlabel("words"); ax.set_ylabel("reviews"); ax.legend()
plt.tight_layout(); plt.savefig(f"{FIG}/length_distribution.png", dpi=110); plt.close()

# Fig 3: category x sentiment
fig, ax = plt.subplots(figsize=(7, 4))
pd.crosstab(df["category"], df["sentiment"]).plot.bar(
    ax=ax, color=["#d55e5e", "#5e9dd5"])
ax.set_title("Category x sentiment"); ax.set_ylabel("reviews")
plt.xticks(rotation=20, ha="right")
plt.tight_layout(); plt.savefig(f"{FIG}/category_sentiment.png", dpi=110); plt.close()

print("\nSaved figures: class_distribution.png, length_distribution.png, category_sentiment.png")
