from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np


class SoftmaxLR:
    def __init__(self, l2: float = 1e-4, epochs: int = 30, lr: float = 0.02, batch: int = 1024, seed: int = 7):
        self.l2, self.epochs, self.lr, self.batch, self.seed = l2, epochs, lr, batch, seed

    def fit(self, X: np.ndarray, y) -> "SoftmaxLR":
        X = np.asarray(X, dtype=np.float32)
        self.classes_, yi = np.unique(np.asarray(y), return_inverse=True)
        n, d = X.shape
        K = len(self.classes_)
        rng = np.random.default_rng(self.seed)
        W = np.zeros((d, K), np.float32)
        b = np.log(np.bincount(yi, minlength=K) / n + 1e-9).astype(np.float32)
        mW, vW, mb, vb = np.zeros_like(W), np.zeros_like(W), np.zeros_like(b), np.zeros_like(b)
        Y = np.eye(K, dtype=np.float32)[yi]
        t = 0
        for _ in range(self.epochs):
            for s in range(0, n, self.batch):
                idx = rng.permutation(n)[: self.batch] if n > self.batch else np.arange(n)
                xb, yb = X[idx], Y[idx]
                z = xb @ W + b
                z -= z.max(1, keepdims=True)
                p = np.exp(z)
                p /= p.sum(1, keepdims=True)
                g = (p - yb) / len(idx)
                gW = xb.T @ g + self.l2 * W
                gb = g.sum(0)
                t += 1
                for prm, grd, m, v in ((W, gW, mW, vW), (b, gb, mb, vb)):
                    m *= 0.9; m += 0.1 * grd
                    v *= 0.999; v += 0.001 * grd * grd
                    prm -= self.lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        self.W, self.b = W, b
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        out = []
        for s in range(0, len(X), 20000):
            z = np.asarray(X[s:s + 20000], dtype=np.float32) @ self.W + self.b
            z -= z.max(1, keepdims=True)
            p = np.exp(z)
            out.append(p / p.sum(1, keepdims=True))
        return np.vstack(out) if out else np.zeros((0, len(self.classes_)))


def kfold(n: int, k: int = 5, seed: int = 7):
    perm = np.random.default_rng(seed).permutation(n)
    folds = np.array_split(perm, k)
    for i in range(k):
        yield np.concatenate([folds[j] for j in range(k) if j != i]), folds[i]


def cross_val_proba(make, X, y, k: int = 5) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y)
    classes = np.unique(y)
    P = np.zeros((len(y), len(classes)), np.float32)
    for tr, te in kfold(len(y), k):
        m = make().fit(X[tr], y[tr])
        pos = {c: i for i, c in enumerate(classes)}
        Pp = m.predict_proba(X[te])
        for j, c in enumerate(m.classes_):
            P[te, pos[c]] = Pp[:, j]
    return P, classes


def accuracy(y, yhat) -> float:
    y, yhat = np.asarray(y), np.asarray(yhat)
    return float((y == yhat).mean()) if len(y) else 0.0


def macro_f1(y, yhat) -> float:
    y, yhat = np.asarray(y), np.asarray(yhat)
    f = []
    for c in np.unique(y):
        tp = np.sum((yhat == c) & (y == c)); fp = np.sum((yhat == c) & (y != c)); fn = np.sum((yhat != c) & (y == c))
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f.append(2 * p * r / (p + r) if p + r else 0.0)
    return float(np.mean(f)) if f else 0.0


def cohen_kappa(a, b):
    a, b = list(map(str, a)), list(map(str, b))
    if not a:
        return None
    labels = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[l] * cb[l] for l in labels) / (n * n)
    return None if pe == 1 else (po - pe) / (1 - pe)


def kmeans(X: np.ndarray, k: int, iters: int = 25, seed: int = 7, init_sample: int = 20000):
    X = np.asarray(X, dtype=np.float32)
    rng = np.random.default_rng(seed)
    S = X[rng.choice(len(X), min(init_sample, len(X)), replace=False)]
    C = [S[rng.integers(len(S))]]
    d2 = ((S - C[0]) ** 2).sum(1)
    for _ in range(1, k):
        p = d2 / d2.sum() if d2.sum() > 0 else None
        C.append(S[rng.choice(len(S), p=p)])
        d2 = np.minimum(d2, ((S - C[-1]) ** 2).sum(1))
    C = np.vstack(C)
    xx = (X ** 2).sum(1)
    labels = np.zeros(len(X), int)
    for _ in range(iters):
        cc = (C ** 2).sum(1)
        for s in range(0, len(X), 20000):
            D = xx[s:s + 20000, None] - 2 * X[s:s + 20000] @ C.T + cc[None, :]
            labels[s:s + 20000] = D.argmin(1)
        newC = np.vstack([X[labels == j].mean(0) if np.any(labels == j) else C[j] for j in range(k)])
        if np.allclose(newC, C, atol=1e-5):
            C = newC
            break
        C = newC
    return labels, C


STOP = set("""a an the and or but if to of in on at for with from by is are was were be been being it its this that
these those i me my we our you your he she they them his her their not no yes very so too just also than then there
here have has had do does did done will would can could should get got go went one two app service services urban
company uc good bad nice ok okay please thanks thank time all any more most some what when which who why how about
as up out into over after before again only even really much many well like""".split())


def top_terms(docs: list[str], n: int = 8) -> list[list[str]]:
    tok = re.compile(r"[a-z\u0900-\u097F]{3,}")
    counts = [Counter(w for w in tok.findall(d.lower()) if w not in STOP) for d in docs]
    df = Counter()
    for c in counts:
        df.update(set(c))
    K = len(docs)
    out = []
    for c in counts:
        tot = sum(c.values()) or 1
        sc = {w: (v / tot) * math.log(1 + K / df[w]) for w, v in c.items() if v >= 2}
        out.append([w for w, _ in sorted(sc.items(), key=lambda x: -x[1])[:n]])
    return out