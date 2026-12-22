# final_detector.py — label-free causal normalisation; streaming + class-mix tests
# usage: python3 final_detector.py feat12.csv [gam|lin] [K]
import sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.preprocessing import KBinsDiscretizer
from sklearn.linear_model import LogisticRegression

path  = sys.argv[1] if len(sys.argv) > 1 else "feat12.csv"
MODEL = sys.argv[2] if len(sys.argv) > 2 else "gam"
K     = float(sys.argv[3]) if len(sys.argv) > 3 else 10
B = 8
d = pd.read_csv(path); F = [c for c in d.columns if c.startswith("f")]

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
        if MODEL == "gam":
            self.kb = KBinsDiscretizer(B, encode="onehot-dense", strategy="quantile").fit(Z)
            Z = self.kb.transform(Z)
        self.lr = LogisticRegression(C=0.3, max_iter=3000).fit(Z, y); return self
    def predict(self, Z):
        if MODEL == "gam": Z = self.kb.transform(Z)
        return self.lr.predict(Z)

def balacc(y, p):
    return 0.5 * (((p == 1) & (y == 1)).sum() / max((y == 1).sum(), 1)
                + ((p == 0) & (y == 0)).sum() / max((y == 0).sum(), 1))

def loso(order, N, mix=None):
    P = []
    acc, bal = [], []
    for s in d.subject.unique():
        tr, te = d[d.subject != s], d[d.subject == s]
        g = tr.groupby("subject")[F]; mu0 = g.mean().mean().values; sd0 = g.std().mean().values
        parts = [order(x) for _, x in tr.groupby("subject")]
        Ztr = np.vstack([causal_z(x[F].values, mu0, sd0, N) for x in parts])
        ytr = np.concatenate([x.y.values for x in parts])
        det = Detector().fit(Ztr, ytr)
        if mix is None:                                   # streaming
            te = order(te); Zte = causal_z(te[F].values, mu0, sd0, N)
        else:                                             # calibrate with `mix` pain, then freeze
            bl, pa = te[te.y == 0], te[te.y == 1]
            kpa = int(round(mix / (1 - mix) * len(bl)))
            cal = pd.concat([bl, pa.sample(n=min(kpa, len(pa)), random_state=0)])[F].values
            w = len(cal) / (len(cal) + K)
            mu = w * cal.mean(0) + (1 - w) * mu0
            sd = np.sqrt(w * cal.var(0) + (1 - w) * sd0 ** 2)
            Zte = (te[F].values - mu) / sd
        p = det.predict(Zte)
        P.append(pd.DataFrame({"subject": s, "y": te.y.values,
                               "p_eda": det.lr.predict_proba(det.kb.transform(Zte))[:, 1]}))
        y = te.y.values
        acc.append((p == y).mean()); bal.append(balacc(y, p))
    pd.concat(P).to_csv("selective_87_gam.csv", index=False)

    return np.mean(acc), np.mean(bal)

rand = lambda k: (lambda x: x.sample(frac=1, random_state=k))
print(f"{path}: {d.subject.nunique()} participants, {len(F)} features, model={MODEL}, K={K:g}")
for N in [5, 10, 20, 40]:
    r = np.mean([loso(rand(k), N) for k in range(3)], 0)
    print(f"causal N={N:2d} | random order acc {r[0]:.3f} bal {r[1]:.3f}")
for mix in [0.0, 0.10, 0.25, 0.50]:
    a = loso(rand(0), 10, mix=mix)
    print(f"class-mix {int(mix*100):2d}% pain -> acc {a[0]:.3f} bal {a[1]:.3f}")
