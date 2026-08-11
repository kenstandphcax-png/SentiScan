"""
Resumable trainer for the BiLSTM sentiment model (CPU-friendly).

Guarantees:
- test set split off first and written to disk; NEVER read during training.
- vocabulary built from TRAIN split only.
- model selection uses VALIDATION loss (early stopping + best checkpoint).
- resumable: saves full state each epoch so training can run in short bursts.
"""
import os, json, random, argparse
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from tokenizer import Vocab
from dataset import ReviewDataset, collate_pad
from model import BiLSTMClassifier, BiLSTMMaxPool

SEED = 42
ART = "/home/claude/sentiment/artifacts"
DATA = "/home/claude/sentiment/data"

CFG = dict(embed_dim=100, hidden_dim=64, num_layers=1, dropout=0.4,
           lr=1e-3, batch_size=128, max_len=150, vocab_size=20000,
           min_freq=2, max_epochs=8, patience=2, weight_decay=0.0)

ARCHES = {"lstm": BiLSTMClassifier, "maxpool": BiLSTMMaxPool}


def set_seed(s=SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def make_splits():
    if all(os.path.exists(f"{DATA}/{s}.csv") for s in ("train", "val", "test")):
        return
    df = pd.read_csv(f"{DATA}/clean.csv")
    tr, tmp = train_test_split(df, test_size=0.30, stratify=df["label"],
                               random_state=SEED, shuffle=True)
    va, te = train_test_split(tmp, test_size=0.50, stratify=tmp["label"],
                              random_state=SEED, shuffle=True)
    tr.to_csv(f"{DATA}/train.csv", index=False)
    va.to_csv(f"{DATA}/val.csv", index=False)
    te.to_csv(f"{DATA}/test.csv", index=False)


def run_epoch(model, loader, crit, opt, train):
    model.train() if train else model.eval()
    tot, correct, n = 0.0, 0, 0
    torch.set_grad_enabled(train)
    for x, lengths, y in loader:
        logits = model(x, lengths)
        loss = crit(logits, y)
        if train:
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        tot += loss.item() * len(y)
        correct += ((torch.sigmoid(logits) > 0.5).float() == y).sum().item()
        n += len(y)
    return tot / n, correct / n


def main(budget, arch, weight_decay, run_name):
    set_seed()
    os.makedirs(ART, exist_ok=True)
    make_splits()
    CFG["weight_decay"] = weight_decay
    ckpt = f"{ART}/state_{run_name}.pt"
    best_path = f"{ART}/model_{run_name}.pt"
    tr_df = pd.read_csv(f"{DATA}/train.csv")
    va_df = pd.read_csv(f"{DATA}/val.csv")

    if os.path.exists(f"{ART}/vocab.json"):
        vocab = Vocab.load(f"{ART}/vocab.json")
    else:
        vocab = Vocab(CFG["vocab_size"], CFG["min_freq"]).build(tr_df["clean_text"])
        vocab.save(f"{ART}/vocab.json")

    def loader(df, shuf):
        ds = ReviewDataset(df["clean_text"], df["label"], vocab, CFG["max_len"])
        return DataLoader(ds, batch_size=CFG["batch_size"], shuffle=shuf,
                          collate_fn=collate_pad)
    tl, vl = loader(tr_df, True), loader(va_df, False)

    model = ARCHES[arch](len(vocab), CFG["embed_dim"], CFG["hidden_dim"],
                         CFG["num_layers"], CFG["dropout"])

    # Optionally initialise the embedding layer from cached GloVe vectors.
    if CFG.get("use_glove") and not os.path.exists(ckpt):
        from embeddings import build_embedding_matrix
        mat, cov = build_embedding_matrix(vocab, CFG["embed_dim"])
        model.embedding.weight.data.copy_(torch.tensor(mat))
        print(f"Initialised embeddings from GloVe (coverage {cov:.1%})")

    crit = torch.nn.BCEWithLogitsLoss()
    opt = torch.optim.Adam(model.parameters(), lr=CFG["lr"],
                           weight_decay=CFG["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, "min", factor=0.5, patience=1)

    start_epoch, best_val, wait, history = 1, float("inf"), 0, []
    if os.path.exists(ckpt):
        st = torch.load(ckpt)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"]); start_epoch = st["epoch"] + 1
        best_val, wait, history = st["best_val"], st["wait"], st["history"]
        print(f"Resumed at epoch {start_epoch} (best val {best_val:.4f}, wait {wait})")

    stop = False
    done_this_call = 0
    for epoch in range(start_epoch, CFG["max_epochs"] + 1):
        if done_this_call >= budget:
            break
        trl, tra = run_epoch(model, tl, crit, opt, True)
        val, vaa = run_epoch(model, vl, crit, opt, False)
        sched.step(val)
        history.append(dict(epoch=epoch, train_loss=trl, train_acc=tra,
                            val_loss=val, val_acc=vaa))
        print(f"epoch {epoch:2d} | train loss {trl:.4f} acc {tra:.4f} | "
              f"val loss {val:.4f} acc {vaa:.4f}", flush=True)
        if val < best_val - 1e-4:
            best_val, wait = val, 0
            torch.save(model.state_dict(), best_path)
        else:
            wait += 1
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(),
                        sched=sched.state_dict(), epoch=epoch, best_val=best_val,
                        wait=wait, history=history), ckpt)
        done_this_call += 1
        if wait >= CFG["patience"]:
            print(f"Early stopping (best val {best_val:.4f})"); stop = True; break

    with open(f"{ART}/config_{run_name}.json", "w") as f:
        cfg = dict(CFG); cfg["seed"] = SEED; cfg["vocab_size_final"] = len(vocab)
        cfg["arch"] = arch; cfg["run_name"] = run_name
        json.dump(cfg, f, indent=2)
    with open(f"{ART}/history_{run_name}.json", "w") as f:
        json.dump(history, f, indent=2)
    reached = history[-1]["epoch"] if history else 0
    finished = stop or reached >= CFG["max_epochs"]
    print(f"[DONE_FLAG={finished}] epochs_completed={reached}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=2, help="epochs to run this call")
    ap.add_argument("--arch", default="lstm", choices=["lstm", "maxpool"])
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--use_glove", action="store_true")
    ap.add_argument("--run_name", default=None)
    ap.add_argument("--fresh", action="store_true")
    a = ap.parse_args()
    CFG["use_glove"] = a.use_glove
    run_name = a.run_name or a.arch
    if a.fresh:
        for p in (f"{ART}/state_{run_name}.pt", f"{ART}/model_{run_name}.pt"):
            if os.path.exists(p): os.remove(p)
    main(a.budget, a.arch, a.weight_decay, run_name)
