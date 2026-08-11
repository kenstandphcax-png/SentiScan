"""PyTorch Dataset + collate function that pads a batch to its longest sequence."""
import torch
from torch.utils.data import Dataset


class ReviewDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_len):
        self.texts = list(texts)
        self.labels = list(labels)
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        ids = self.vocab.encode(self.texts[i], self.max_len)
        if len(ids) == 0:            # safety: never emit an empty sequence
            ids = [1]
        return torch.tensor(ids, dtype=torch.long), \
            torch.tensor(self.labels[i], dtype=torch.float32)


def collate_pad(batch):
    """Pad variable-length sequences to the batch max; return lengths for packing."""
    seqs, labels = zip(*batch)
    lengths = torch.tensor([len(s) for s in seqs], dtype=torch.long)
    maxlen = int(lengths.max())
    padded = torch.zeros(len(seqs), maxlen, dtype=torch.long)  # 0 == <pad>
    for i, s in enumerate(seqs):
        padded[i, :len(s)] = s
    return padded, lengths, torch.stack(labels)
