"""
fp_core.py -- Forward Projection (FP) and the Stream-Ridge / Joint-FP / Ensemble / Fast-Solve
modifications, implemented in NumPy (+SciPy Cholesky).  No backpropagation, no feedback.

Base FP   : O'Shea & Rajendran, Nat. Commun. 17, 2414 (2026)  -- Eq. (1),(2),(4)
Variants  : "Four Refinements to Forward Projection" compendium (Joint-FP, Stream-Ridge,
            Ensemble-FP, Fast-Solve FP)  -- Eq. (8)-(15), (19)

NOTE: the exact convolutional implementation of the original paper is in its Supplementary
S.3 / GitHub repo (github.com/robertoshea/forward_projection).  This file re-implements the
method from the paper's main text, so absolute numbers can differ slightly from the paper.
"""
import time
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.linalg import cho_factor, cho_solve
from sklearn.metrics import roc_auc_score

LAM_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]   # scale-free lambda-tilde grid
BETA_GRID = [0.25, 0.5, 1.0]                              # Joint-FP label-shift grid
EPS = 1e-3


# ----------------------------------------------------------------------------- helpers
def onehot(y, K):
    Y = np.zeros((len(y), K), dtype=np.float32)
    Y[np.arange(len(y)), y] = 1.0
    return Y


def unfold(x, stride):
    """3x3 'same' patches. x:(n,C,H,W) -> rows:(n*Ho*Wo, C*9)."""
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    w = sliding_window_view(xp, (3, 3), axis=(2, 3))[:, :, ::stride, ::stride]
    n, C, Ho, Wo = w.shape[:4]
    rows = np.ascontiguousarray(w.transpose(0, 2, 3, 1, 4, 5).reshape(n * Ho * Wo, C * 9))
    return rows, n, Ho, Wo


def softmax(s):
    e = np.exp(s - s.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def metrics(scores, y):
    K = scores.shape[1]
    acc = float((scores.argmax(1) == y).mean())
    try:
        if K == 2:
            auc = roc_auc_score(y, scores[:, 1] - scores[:, 0])
        else:
            auc = roc_auc_score(y, softmax(scores), multi_class="ovr", labels=list(range(K)))
    except ValueError:
        auc = float("nan")
    return float(auc), acc


# ----------------------------------------------------------------------------- sufficient statistics
class Stats:
    """Additive sufficient statistics (N, sum a, sum z, G=A'A, C=A'Z, T=sum z^2): memory independent of N."""

    def __init__(self, d, m):
        self.N = 0
        self.sa = np.zeros(d)
        self.sz = np.zeros(m)
        self.G = np.zeros((d, d))
        self.C = np.zeros((d, m))
        self.T = 0.0

    def add(self, a, z, gram=True):
        self.N += len(a)
        self.sz += z.sum(0, dtype=np.float64)
        self.C += a.T @ z                      # float32 product, float64 accumulation (Fast-Solve, part 4)
        self.T += float(np.square(z, dtype=np.float64).sum())
        if gram:
            self.sa += a.sum(0, dtype=np.float64)
            self.G += a.T @ a

    def share_gram(self, other):
        self.G, self.sa = other.G, other.sa

    def merged(self, o):
        s = Stats(self.G.shape[0], self.C.shape[1])
        s.N = self.N + o.N
        s.sa, s.sz, s.G, s.C, s.T = self.sa + o.sa, self.sz + o.sz, self.G + o.G, self.C + o.C, self.T + o.T
        return s


def solve(st, lam_tilde=None, lam_abs=None, intercept=True):
    """Ridge solution.  Base FP: lam_abs fixed, no intercept (Eq. 2).
    Stream-Ridge: centred, lam = lam_tilde * tr(Gc)/d (Eq. 12-14), Cholesky solve (Eq. 19)."""
    d, m = st.C.shape
    if intercept:
        ab, zb = st.sa / st.N, st.sz / st.N
        Gc = st.G - st.N * np.outer(ab, ab)
        Cc = st.C - st.N * np.outer(ab, zb)
    else:
        ab, zb, Gc, Cc = np.zeros(d), np.zeros(m), st.G, st.C
    lam = lam_abs if lam_abs is not None else lam_tilde * np.trace(Gc) / d
    lam = max(lam, 1e-12)
    M = Gc + lam * np.eye(d)
    try:
        W = cho_solve(cho_factor(M), Cc)
    except np.linalg.LinAlgError:
        W = np.linalg.solve(M + 1e-8 * np.trace(M) / d * np.eye(d), Cc)
    b = zb - ab @ W if intercept else np.zeros(m)
    return W, b


def rss(sv, W, b):
    """Held-out residual sum of squares from held-out statistics only (Eq. 15)."""
    return (sv.T - 2 * np.sum(W * sv.C) - 2 * sv.sz @ b + np.sum(W * (sv.G @ W))
            + 2 * (sv.sa @ W) @ b + sv.N * (b @ b))


# ----------------------------------------------------------------------------- layer
class Layer:
    def __init__(self, kind, d_in, m, stride, rng, K):
        self.kind, self.stride, self.m = kind, stride, m
        self.Q = rng.standard_normal((d_in, m)).astype(np.float32)
        self.U = rng.standard_normal((K, m)).astype(np.float32)
        self.W = None
        self.b = None
        self.beta = None

    def rows(self, A):
        if self.kind == "conv":
            r, n, Ho, Wo = unfold(A, self.stride)
            return r, n, Ho * Wo, (Ho, Wo)
        A = A.reshape(len(A), -1)
        return A, len(A), 1, None

    def forward(self, A):
        r, n, rps, hw = self.rows(A)
        z = r @ self.W.astype(np.float32) + self.b.astype(np.float32)
        np.maximum(z, 0, out=z)
        if self.kind == "conv":
            return np.ascontiguousarray(z.reshape(n, hw[0], hw[1], self.m).transpose(0, 3, 1, 2))
        return z


def make_batches(idx, bs):
    for i in range(0, len(idx), bs):
        yield idx[i:i + bs]


# ----------------------------------------------------------------------------- network
class FPNet:
    """
    mode     : 'fp'  (base FP, sign targets, fixed lambda, no intercept)  |  'rf' (random features)
    target   : 'sign' (Eq. 4) or 'joint' (Eq. 8, tanh(AQ + beta*YU))
    stream   : Stream-Ridge (centring + scale-free lambda + hold-out selection)
    arch     : list of (kind, width, stride); kind in {'conv','dense'}
    pos_frac : fraction of spatial positions used in accumulation for conv layers (Fast-Solve, part 3)
    """

    def __init__(self, K, arch, target="sign", stream=False, mode="fp", seed=0, pos_frac=0.25,
                 holdout=0.2, lam_hidden=10.0, lam_out=1.0):
        self.K, self.arch, self.target, self.stream, self.mode = K, arch, target, stream, mode
        self.seed, self.pos_frac, self.holdout = seed, pos_frac, holdout
        self.lam_hidden, self.lam_out = lam_hidden, lam_out
        self.layers, self.Wout, self.bout = [], None, None
        self.fit_time = 0.0

    # ---- splits
    def _split(self, y, rng):
        n = len(y)
        need_val = self.stream or self.target == "joint"
        if not need_val or self.mode == "rf":
            return np.arange(n), np.array([], dtype=int)
        va = []
        for c in np.unique(y):
            ic = rng.permutation(np.where(y == c)[0])
            va += list(ic[:max(1, int(round(self.holdout * len(ic))))])
        va = np.array(sorted(va))
        tr = np.setdiff1d(np.arange(n), va)
        return tr, va

    # ---- accumulation pass for one layer
    def _acc(self, L, A, Y, idx, beta, seed, bs, gram_from=None):
        st = Stats(L.Q.shape[0], L.m)
        prng = np.random.default_rng(seed)       # identical row subset for every beta -> Gram can be shared
        YU_all = Y @ L.U
        for b in make_batches(idx, bs):
            r, n, rps, _ = L.rows(A[b])
            if L.kind == "conv" and self.pos_frac < 1.0:
                sel = prng.random(len(r)) < self.pos_frac
                r = r[sel]
                YU = np.repeat(YU_all[b], rps, axis=0)[sel]
            else:
                YU = np.repeat(YU_all[b], rps, axis=0)
            aQ = r @ L.Q
            z = np.tanh(aQ + beta * YU) if self.target == "joint" else np.sign(aQ) + np.sign(YU)
            st.add(r, z.astype(np.float32), gram=gram_from is None)
        if gram_from is not None:
            st.share_gram(gram_from)
        return st

    def _local_acc(self, L, A, y, idx, W, b, beta, bs):
        """Local label prediction accuracy with the exact artanh decoder (Eq. 10)."""
        Up = np.linalg.pinv(L.U).astype(np.float32)
        correct = 0
        for bi in make_batches(idx, bs):
            r, n, rps, _ = L.rows(A[bi])
            z = np.clip(r @ W.astype(np.float32) + b.astype(np.float32), -1 + EPS, 1 - EPS)
            yh = ((np.arctanh(z) - r @ L.Q) / beta) @ Up
            yh = yh.reshape(n, rps, -1).mean(1)
            correct += int((yh.argmax(1) == y[bi]).sum())
        return correct / max(1, len(idx))

    def _fit_layer(self, L, A, Y, y, tr, va, li, bs):
        if self.mode == "rf":
            d = L.Q.shape[0]
            L.W = np.random.default_rng(self.seed + 17 * li).standard_normal((d, L.m)) * np.sqrt(2.0 / d)
            L.b = np.zeros(L.m)
            return
        joint = self.target == "joint"
        betas = BETA_GRID if joint else [None]
        seed = self.seed * 1000 + li
        st0, best = None, None
        for beta in betas:
            st_tr = self._acc(L, A, Y, tr, beta, seed, bs, gram_from=st0)
            st0 = st0 or st_tr
            st_va = self._acc(L, A, Y, va, beta, seed + 7, bs) if len(va) else None
            if self.stream:
                cands = []
                for lt in LAM_GRID:
                    W, b = solve(st_tr, lam_tilde=lt)
                    cands.append((rss(st_va, W, b), lt, W, b))
                _, lam, W, b = min(cands, key=lambda c: c[0])
                key = ("tilde", lam)
            else:
                W, b = solve(st_tr, lam_abs=self.lam_hidden, intercept=False)
                key = ("abs", self.lam_hidden)
            score = self._local_acc(L, A, y, va, W, b, beta, bs) if joint else 0.0
            if best is None or score > best[0]:
                best = (score, beta, key, st_tr, st_va)
        _, beta, key, st_tr, st_va = best
        st = st_tr.merged(st_va) if st_va is not None else st_tr      # use all data for the final refit
        if key[0] == "tilde":
            L.W, L.b = solve(st, lam_tilde=key[1])
        else:
            L.W, L.b = solve(st, lam_abs=key[1], intercept=False)
        L.beta, L.lam = beta, key[1]

    @staticmethod
    def _features(A):
        return A.mean((2, 3)) if A.ndim == 4 else A.reshape(len(A), -1)

    def fit(self, X, y):
        t0 = time.time()
        rng = np.random.default_rng(self.seed)
        Y = onehot(y, self.K)
        tr, va = self._split(y, rng)
        A = X.astype(np.float32)
        self.layers = []
        for li, (kind, m, stride) in enumerate(self.arch):
            d_in = A.shape[1] * 9 if kind == "conv" else int(np.prod(A.shape[1:]))
            L = Layer(kind, d_in, m, stride, rng, self.K)
            bs = 8 if kind == "conv" else 4096
            r, _, _, _ = L.rows(A[tr[:min(8, len(tr))]])
            L.Q /= max(float((r[:20000] @ L.Q).std()), 1e-8)        # one-off scale calibration of Q
            self._fit_layer(L, A, Y, y, tr, va, li, bs)
            A = np.concatenate([L.forward(A[b]) for b in make_batches(np.arange(len(A)), bs)])
            self.layers.append(L)
        self._fit_readout(self._features(A), Y, tr, va)
        self.fit_time = time.time() - t0
        return self

    def _fit_readout(self, F, Y, tr, va):
        F = F.astype(np.float32)
        if self.stream and len(va):
            s_tr, s_va = Stats(F.shape[1], Y.shape[1]), Stats(F.shape[1], Y.shape[1])
            s_tr.add(F[tr], Y[tr]); s_va.add(F[va], Y[va])
            cands = []
            for lt in LAM_GRID:
                W, b = solve(s_tr, lam_tilde=lt)
                cands.append((rss(s_va, W, b), lt))
            lt = min(cands)[1]
            self.Wout, self.bout = solve(s_tr.merged(s_va), lam_tilde=lt)
        else:
            st = Stats(F.shape[1], Y.shape[1]); st.add(F, Y)
            self.Wout, self.bout = solve(st, lam_abs=self.lam_out, intercept=False)

    def scores(self, X, bs=None):
        out = []
        step = 16 if self.arch[0][0] == "conv" else 4096
        for i in range(0, len(X), step):
            A = X[i:i + step].astype(np.float32)
            for L in self.layers:
                A = L.forward(A)
            out.append(self._features(A) @ self.Wout + self.bout)
        return np.concatenate(out)


class EnsembleFP:
    """Ensemble-FP (Eq. 17): average raw readout scores of E seeds."""

    def __init__(self, E=5, **kw):
        self.nets = []
        self.E, self.kw = E, kw
        self.fit_time = 0.0

    def fit(self, X, y):
        base = self.kw.get("seed", 0)
        kw = {k: v for k, v in self.kw.items() if k != "seed"}
        t0 = time.time()
        self.nets = [FPNet(seed=base + 101 * e, **kw).fit(X, y) for e in range(self.E)]
        self.fit_time = time.time() - t0
        return self

    def scores(self, X):
        return np.mean([n.scores(X) for n in self.nets], axis=0)


# ----------------------------------------------------------------------------- model zoo
def conv_arch(n_blocks=3, base=16):
    """Paper: blocks of two 3x3 conv layers (stride 1 then 2); block l has base*2^(l-1) filters."""
    arch = []
    for l in range(n_blocks):
        w = base * 2 ** l
        arch += [("conv", w, 1), ("conv", w, 2)]
    return arch


def mlp_arch(width=1000, depth=3):
    return [("dense", width, 1)] * depth


VARIANTS = {
    # name: constructor(K, arch, seed, pos_frac)
    "RF": lambda K, a, s, p: FPNet(K, a, mode="rf", seed=s, pos_frac=p),
    "FP (base)": lambda K, a, s, p: FPNet(K, a, seed=s, pos_frac=p),
    "FP + Stream-Ridge": lambda K, a, s, p: FPNet(K, a, stream=True, seed=s, pos_frac=p),
    "FP + Joint": lambda K, a, s, p: FPNet(K, a, target="joint", seed=s, pos_frac=p),
    "FP + Joint + Stream-Ridge": lambda K, a, s, p: FPNet(K, a, target="joint", stream=True, seed=s, pos_frac=p),
    "FP + Joint + Stream-Ridge + Ensemble (E=5)":
        lambda K, a, s, p: EnsembleFP(5, K=K, arch=a, target="joint", stream=True, seed=s, pos_frac=p),
}
