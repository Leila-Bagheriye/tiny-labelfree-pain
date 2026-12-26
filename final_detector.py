# final_detector.py - label-free causal normalisation; streaming, blocked-order and class-mix tests
# usage: python3 final_detector.py feat12.csv [gam|lin] [K]
import os, sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.preprocessing import KBinsDiscretizer
from sklearn.linear_model import LogisticRegression

path  = sys.argv[1] if len(sys.argv) > 1 else "feat12.csv"
MODEL = sys.argv[2] if len(sys.argv) > 2 else "gam"
K     = float(sys.argv[3]) if len(sys.argv) > 3 else 40
B = 8
d = pd.read_csv(path); F = [c for c in d.columns if c.startswith("f")]
TAG = f"{os.path.splitext(os.path.basename(path))[0]}_{MODEL}_K{K:g}"

def causal_z(X, mu0, sd0, N):
    Z = np.empty_like(X, dtype=float)
    for i in range(len(X)):
        R = X[max(0, i - N):i]; n = len(R)
        m = (R.sum(0) + K * mu0) / (n + K)
        v = (((R - m) ** 2).sum(0) + K * sd0 ** 2) / (n + K)
        Z[i] = (X[i] - m) / np.sqrt(v)
    return Z

class Detector:
    def fit(self, Z, y):
        self.kb = KBinsDiscretizer(B, encode="onehot-dense", strategy="quantile").fit(Z) if MODEL == "gam" else None
        self.lr = LogisticRegression(C=0.3, max_iter=3000).fit(self._t(Z), y); return self
    def _t(self, Z): return self.kb.transform(Z) if self.kb is not None else Z
    def proba(self, Z): return self.lr.predict_proba(self._t(Z))[:, 1]

def balacc(y, p):
    return 0.5 * ((p[y == 1] == 1).mean() + (p[y == 0] == 0).mean())

def loso(order, N, mix=None, save=None):
    P, acc, bal = [], [], []
    for s in d.subject.unique():
        tr, te = d[d.subject != s], d[d.subject == s]
        g = tr.groupby("subject")[F]; mu0 = g.mean().mean().values; sd0 = g.std().mean().values
        parts = [order(x) for _, x in tr.groupby("subject")]
        det = Detector().fit(np.vstack([causal_z(x[F].values, mu0, sd0, N) for x in parts]),
                             np.concatenate([x.y.values for x in parts]))
        if mix is None:                      # streaming: past windows only
            te = order(te); Zte = causal_z(te[F].values, mu0, sd0, N)
        else:                                # class mix: all baseline windows + a share of pain, then freeze
            bl, pa = te[te.y == 0], te[te.y == 1]
            kpa = int(round(mix / (1 - mix) * len(bl)))
            cal = pd.concat([bl, pa.sample(n=min(kpa, len(pa)), random_state=0)])[F].values
            w = len(cal) / (len(cal) + K)
            Zte = (te[F].values - (w * cal.mean(0) + (1 - w) * mu0)) / np.sqrt(w * cal.var(0) + (1 - w) * sd0 ** 2)
        q = det.proba(Zte); y = te.y.values; p = (q > 0.5).astype(int)
        P.append(pd.DataFrame({"subject": s, "y": y, "p_eda": q}))
        acc.append((p == y).mean()); bal.append(balacc(y, p))
    if save: pd.concat(P).to_csv(save, index=False); print("saved", save)
    return np.mean(acc), np.mean(bal)

rand = lambda k: (lambda x: x.sample(frac=1, random_state=k))
blocked = lambda x: x.sort_values("y", kind="stable")   # all baseline windows first, then all pain
print(f"{path}: {d.subject.nunique()} participants, {len(F)} features, model={MODEL}, K={K:g}")
for N in [5, 10, 20, 40]:
    # probabilities are saved ONLY for the deployed streaming setting (N = 10), one file per seed
    r = np.mean([loso(rand(k), N, save=f"probs_{TAG}_N10_s{k}.csv" if N == 10 else None) for k in range(3)], 0)
    b = loso(blocked, N)
    print(f"causal N={N:2d} | random order acc {r[0]:.3f} bal {r[1]:.3f} | blocked acc {b[0]:.3f} bal {b[1]:.3f}")
for mix in [0.0, 0.10, 0.25, 0.50]:
    a = loso(rand(0), 10, mix=mix)
    print(f"class-mix {int(mix*100):2d}% pain -> acc {a[0]:.3f} bal {a[1]:.3f}")
