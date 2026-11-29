"""
bp_baseline.py -- backpropagation reference (same CNN / MLP, Adam, early stopping) in PyTorch.
Writes the same CSV schema as run_experiments.py so make_figures.py can plot it together.
NOTE: written to match the paper's protocol (Adam, lr 1e-4 few-shot / 1e-3 full-data, patience 10 / 5,
BatchNorm between blocks) but NOT executed in the environment where this was authored (no PyTorch there).
Run it once on --task synthetic first.
  python bp_baseline.py --task cxr --data_dir /data/chest_xray --reps 20 --out bp_cxr.csv
"""
import argparse, time
import numpy as np, pandas as pd
import torch, torch.nn as nn
from sklearn.metrics import roc_auc_score
from run_experiments import ImageBank, index_cxr, index_oct, load_fmnist, synthetic
from fp_core import metrics

dev = "cuda" if torch.cuda.is_available() else "cpu"


def cnn(K, blocks=3, base=16):
    layers, c = [], 1
    for l in range(blocks):
        w = base * 2 ** l
        layers += [nn.Conv2d(c, w, 3, 1, 1), nn.ReLU(), nn.Conv2d(w, w, 3, 2, 1), nn.ReLU(), nn.BatchNorm2d(w)]
        c = w
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c, K))


def mlp(K, d=784, w=1000):
    return nn.Sequential(nn.Flatten(), nn.Linear(d, w), nn.ReLU(), nn.Linear(w, w), nn.ReLU(),
                         nn.Linear(w, w), nn.ReLU(), nn.Linear(w, K))


def train_bp(model, Xtr, ytr, lr, patience, max_ep=200, bs=32, seed=0, fixed_epochs=0):
    """Early-stopped training (default) or, if fixed_epochs>0, training on ALL samples for a fixed number
    of epochs with no validation split (a fairer baseline when N is tiny)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(Xtr))
    if fixed_epochs > 0:
        tr, va, max_ep = idx, idx[:0], fixed_epochs
    else:
        nv = max(2, int(0.2 * len(idx))); va, tr = idx[:nv], idx[nv:]
    X = torch.tensor(Xtr, dtype=torch.float32, device=dev); y = torch.tensor(ytr, device=dev)
    model.to(dev); opt = torch.optim.Adam(model.parameters(), lr=lr); lossf = nn.CrossEntropyLoss()
    best, bad, state = 1e9, 0, None
    for ep in range(max_ep):
        model.train()
        order = rng.permutation(tr)                      # reshuffle every epoch
        for i in range(0, len(order), bs):
            b = torch.tensor(order[i:i + bs])
            if len(b) < 2: continue
            opt.zero_grad(); lossf(model(X[b]), y[b]).backward(); opt.step()
        if fixed_epochs > 0:
            continue
        model.eval()
        with torch.no_grad():
            vl = lossf(model(X[va]), y[va]).item()
        if vl < best: best, bad, state = vl, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience: break
    if state is not None:
        model.load_state_dict(state)
    return model


@torch.no_grad()
def scores(model, X, bs=256):
    model.eval()
    return np.concatenate([model(torch.tensor(X[i:i + bs], dtype=torch.float32, device=dev)).cpu().numpy()
                           for i in range(0, len(X), bs)])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["synthetic", "fmnist", "cxr", "oct"])
    ap.add_argument("--data_dir"); ap.add_argument("--ns", type=int, nargs="+", default=[5, 10, 20, 30, 40, 50])
    ap.add_argument("--reps", type=int, default=10); ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--blocks", type=int, default=3); ap.add_argument("--out", required=True)
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--fixed_epochs", type=int, default=0)
    ap.add_argument("--name", default="BP (reference)")
    a = ap.parse_args(); rows = []
    if a.task == "fmnist":
        (Xtr, ytr), (Xte, yte), K = load_fmnist()
        for rep in range(a.reps):
            t = time.time(); m = train_bp(mlp(K), Xtr, ytr, 1e-3, 5, bs=128, seed=rep); ft = time.time() - t
            au, ac = metrics(scores(m, Xte), yte); tau, tac = metrics(scores(m, Xtr[:10000]), ytr[:10000])
            rows.append(dict(task="fmnist", N_per_class="full", rep=rep, variant="BP (reference)", train_auc=tau,
                             test_auc=au, train_acc=tac, test_acc=ac, fit_time_s=ft))
            pd.DataFrame(rows).to_csv(a.out, index=False)
    else:
        bank = ImageBank(a.size)
        if a.task == "synthetic":
            Xte, yte = synthetic(400, np.random.default_rng(0)); K = 2
        else:
            (ptr, yall), (pte, yte), K = (index_cxr if a.task == "cxr" else index_oct)(a.data_dir); Xte = bank.load(pte)
        for N in a.ns:
            for rep in range(a.reps):
                rng = np.random.default_rng(10_000 * N + rep)           # identical subsets to run_experiments.py
                if a.task == "synthetic": Xtr, ytr = synthetic(N * K, rng)
                else:
                    sel = np.concatenate([rng.choice(np.where(yall == c)[0], N, replace=False) for c in range(K)])
                    Xtr, ytr = bank.load(ptr[sel]), yall[sel]
                t = time.time(); m = train_bp(cnn(K, a.blocks), Xtr, ytr, a.lr, 10, bs=16, seed=rep, fixed_epochs=a.fixed_epochs); ft = time.time() - t
                au, ac = metrics(scores(m, Xte), yte); tau, tac = metrics(scores(m, Xtr), ytr)
                rows.append(dict(task=a.task, N_per_class=N, rep=rep, variant=a.name, train_auc=tau, test_auc=au,
                                 train_acc=tac, test_acc=ac, fit_time_s=ft))
                pd.DataFrame(rows).to_csv(a.out, index=False); print(rows[-1], flush=True)
