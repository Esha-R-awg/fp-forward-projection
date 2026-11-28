"""
run_experiments.py -- runs all FP variants and writes results.csv

Examples
  python run_experiments.py --task synthetic --reps 3                      # 1-minute smoke test
  python run_experiments.py --task fmnist --reps 5                         # benchmark (full data, MLP 3x1000)
  python run_experiments.py --task cxr --data_dir /data/chest_xray --reps 20   # few-shot, 3-class
  python run_experiments.py --task oct --data_dir /data/OCT2017   --reps 20   # few-shot, CNV vs NORMAL
Add  --pos_frac 1.0  for exact (non-subsampled) conv accumulation;  --size 64  for faster runs.
"""
import argparse, os, time, glob
import numpy as np
import pandas as pd
from PIL import Image
from fp_core import VARIANTS, conv_arch, mlp_arch, metrics

# ----------------------------------------------------------------------------- data
class ImageBank:
    """Lazy image loader (greyscale, [0,1], bilinear resize) with cache."""

    def __init__(self, size):
        self.size, self.cache = size, {}

    def get(self, path):
        if path not in self.cache:
            im = Image.open(path).convert("L").resize((self.size, self.size), Image.BILINEAR)
            self.cache[path] = np.asarray(im, dtype=np.float32)[None] / 255.0
        return self.cache[path]

    def load(self, paths):
        return np.stack([self.get(p) for p in paths])


def list_imgs(folder):
    out = []
    for ext in ("jpeg", "jpg", "png"):
        out += glob.glob(os.path.join(folder, f"*.{ext}"))
    return sorted(out)


def index_cxr(root):
    """Kermany chest_xray/{train,test}/{NORMAL,PNEUMONIA}; pneumonia split by filename into bacteria / virus."""
    def idx(split):
        paths, labels = [], []
        for p in list_imgs(os.path.join(root, split, "NORMAL")):
            paths.append(p); labels.append(0)
        for p in list_imgs(os.path.join(root, split, "PNEUMONIA")):
            n = os.path.basename(p).lower()
            paths.append(p); labels.append(1 if "virus" in n else 2 if "bacteria" in n else -1)
        paths, labels = np.array(paths), np.array(labels)
        keep = labels >= 0
        return paths[keep], labels[keep]
    return idx("train"), idx("test"), 3


def index_oct(root):
    """Kermany OCT2017/{train,test}/{NORMAL,CNV}  (binary).
    The paper used its own pre-processed split (Mendeley 'fp_datasets'); use that for exact replication."""
    def idx(split):
        paths, labels = [], []
        for c, name in enumerate(["NORMAL", "CNV"]):
            ps = list_imgs(os.path.join(root, split, name))
            paths += ps; labels += [c] * len(ps)
        return np.array(paths), np.array(labels)
    return idx("train"), idx("test"), 2


def load_fmnist():
    from sklearn.datasets import fetch_openml
    d = fetch_openml("Fashion-MNIST", version=1, as_frame=False, parser="auto")
    X = (d.data.astype(np.float32) / 255.0).reshape(-1, 784)
    y = d.target.astype(int)
    return (X[:60000], y[:60000]), (X[60000:], y[60000:]), 10


def synthetic(n, rng, size=32):
    X = rng.standard_normal((n, 1, size, size)).astype(np.float32) * 0.8
    y = np.arange(n) % 2
    xx = np.arange(size)
    tex = np.sin(xx[None, :] * 0.9 + xx[:, None] * 0.4)
    X[y == 1, 0] += 0.5 * tex
    return X, y


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["synthetic", "fmnist", "cxr", "oct"])
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--ns", type=int, nargs="+", default=[5, 10, 20, 30, 40, 50], help="train samples per class (few-shot)")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--pos_frac", type=float, default=0.25)
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or f"results_{a.task}.csv"
    rows = []

    def record(name, N, rep, model, Xtr, ytr, Xte, yte):
        s_tr, s_te = model.scores(Xtr), model.scores(Xte)
        tr_auc, tr_acc = metrics(s_tr, ytr)
        te_auc, te_acc = metrics(s_te, yte)
        rows.append(dict(task=a.task, N_per_class=N, rep=rep, variant=name, train_auc=tr_auc, test_auc=te_auc,
                         train_acc=tr_acc, test_acc=te_acc, fit_time_s=model.fit_time))
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"[{a.task}] N={N} rep={rep} {name:45s} AUC={te_auc:.3f} acc={te_acc:.3f} ({model.fit_time:.1f}s)", flush=True)

    if a.task == "fmnist":                                      # benchmark: full data, MLP 3x1000
        (Xtr, ytr), (Xte, yte), K = load_fmnist()
        arch = mlp_arch(1000, 3)
        for rep in range(a.reps):
            for name in a.variants:
                m = VARIANTS[name](K, arch, rep, 1.0).fit(Xtr, ytr)
                record(name, "full", rep, m, Xtr[:10000], ytr[:10000], Xte, yte)
        return

    bank = ImageBank(a.size)
    if a.task == "synthetic":
        rng = np.random.default_rng(0)
        Xte, yte = synthetic(400, rng); K = 2
        arch = conv_arch(2, 8)
        pool = None
    else:
        (ptr, ytr_all), (pte, yte), K = (index_cxr if a.task == "cxr" else index_oct)(a.data_dir)
        Xte = bank.load(pte)
        arch = conv_arch(a.blocks, 16)

    for N in a.ns:
        for rep in range(a.reps):
            rng = np.random.default_rng(10_000 * N + rep)       # same few-shot subset for every method
            if a.task == "synthetic":
                Xtr, ytr = synthetic(N * K, rng)
            else:
                sel = np.concatenate([rng.choice(np.where(ytr_all == c)[0], N, replace=False) for c in range(K)])
                Xtr, ytr = bank.load(ptr[sel]), ytr_all[sel]
            for name in a.variants:
                m = VARIANTS[name](K, arch, rep, a.pos_frac).fit(Xtr, ytr)
                record(name, N, rep, m, Xtr, ytr, Xte, yte)


if __name__ == "__main__":
    main()
