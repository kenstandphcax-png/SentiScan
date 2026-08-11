"""
Compact bidirectional-LSTM sentiment classifier.

Architecture (Decision -> Reason):
- Embedding (learned)          : turn word ids into dense vectors.
- Bidirectional LSTM           : read the review left->right AND right->left, so
                                 context on both sides informs each word. Good for
                                 negation ("not good") which pure bag-of-words misses.
- Dropout                      : reduce overfitting on a modest (~5.5k) train set.
- Linear -> 1 logit            : binary output; we use BCEWithLogitsLoss (numerically
                                 stable) and apply sigmoid only at inference.
"""
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence


class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim=100, hidden_dim=64,
                 num_layers=1, dropout=0.4, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=num_layers,
                            batch_first=True, bidirectional=True,
                            dropout=dropout if num_layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, 1)  # *2 for the two directions

    def forward(self, x, lengths):
        emb = self.dropout(self.embedding(x))
        packed = pack_padded_sequence(emb, lengths.cpu(), batch_first=True,
                                      enforce_sorted=False)
        _, (h_n, _) = self.lstm(packed)
        # concat final hidden state of forward and backward directions
        h = torch.cat([h_n[-2], h_n[-1]], dim=1)
        return self.fc(self.dropout(h)).squeeze(1)  # raw logits


class BiLSTMMaxPool(nn.Module):
    """
    Improved model: instead of using only the LSTM's final hidden state, we take
    the element-wise MAX over all time steps of the LSTM outputs.

    Hypothesis (why this should help): sentiment-bearing words can appear anywhere
    in a review ("the ending was terrible" mid-text). The last-hidden-state model
    can dilute or forget these; max-pooling lets the network latch onto the single
    strongest sentiment feature at each dimension, regardless of position.
    Weight decay is added at the optimizer for extra regularisation.
    """
    def __init__(self, vocab_size, embed_dim=100, hidden_dim=64,
                 num_layers=1, dropout=0.4, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=num_layers,
                            batch_first=True, bidirectional=True,
                            dropout=dropout if num_layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, 1)

    def forward(self, x, lengths):
        emb = self.dropout(self.embedding(x))
        packed = pack_padded_sequence(emb, lengths.cpu(), batch_first=True,
                                      enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = torch.nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
        # mask padding with -inf so it never wins the max
        mask = (x != 0).unsqueeze(-1)          # (B, T, 1)
        out = out.masked_fill(~mask, float("-inf"))
        pooled, _ = out.max(dim=1)             # (B, 2*hidden)
        return self.fc(self.dropout(pooled)).squeeze(1)
