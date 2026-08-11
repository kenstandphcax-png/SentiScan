"""Build an embedding matrix that maps our Vocab ids to GloVe vectors.

Words present in GloVe get their pretrained vector; words not found (brand
names, typos, rare product terms) keep a small random vector so they can still
be learned. This is the standard way to inject pretrained knowledge.
"""
import numpy as np

ART = "/home/claude/sentiment/artifacts"


def build_embedding_matrix(vocab, dim=100, seed=42):
    rng = np.random.default_rng(seed)
    words = np.load(f"{ART}/glove_vocab.npy")
    vecs = np.load(f"{ART}/glove_vectors.npy")
    glove = {w: i for i, w in enumerate(words)}

    matrix = rng.normal(0, 0.1, size=(len(vocab), dim)).astype("float32")
    matrix[0] = 0.0  # <pad> stays zero
    found = 0
    for word, idx in vocab.stoi.items():
        gi = glove.get(word)
        if gi is not None:
            matrix[idx] = vecs[gi]
            found += 1
    coverage = found / len(vocab)
    return matrix, coverage
