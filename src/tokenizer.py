"""Simple, transparent word-level tokenizer. Vocabulary is built from TRAIN only."""
import json
from collections import Counter

PAD, UNK = "<pad>", "<unk>"


class Vocab:
    def __init__(self, max_size=20000, min_freq=2):
        self.max_size = max_size
        self.min_freq = min_freq
        self.stoi = {PAD: 0, UNK: 1}
        self.itos = {0: PAD, 1: UNK}

    def build(self, texts):
        """Count tokens in the training texts and keep the most frequent."""
        counter = Counter()
        for t in texts:
            counter.update(str(t).split())
        # most_common gives frequency order; apply min_freq and size cap
        for word, freq in counter.most_common():
            if freq < self.min_freq:
                break
            if len(self.stoi) >= self.max_size:
                break
            if word not in self.stoi:
                idx = len(self.stoi)
                self.stoi[word] = idx
                self.itos[idx] = word
        return self

    def encode(self, text, max_len):
        """Map words to ids, truncate to max_len (unknowns -> <unk>)."""
        ids = [self.stoi.get(w, 1) for w in str(text).split()[:max_len]]
        return ids

    def __len__(self):
        return len(self.stoi)

    def save(self, path):
        with open(path, "w") as f:
            json.dump({"stoi": self.stoi, "max_size": self.max_size,
                       "min_freq": self.min_freq}, f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            d = json.load(f)
        v = cls(d["max_size"], d["min_freq"])
        v.stoi = {k: int(i) for k, i in d["stoi"].items()}
        v.itos = {int(i): k for k, i in v.stoi.items()}
        return v
