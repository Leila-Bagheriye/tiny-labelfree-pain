# gam_faith.py — deletion test on the deployed GAM (causal normalisation)
# usage: python3 gam_faith.py feat12.csv [K] [N]
import sys, numpy as np, pandas as pd
from sklearn.preprocessing import KBinsDiscretizer
from sklearn.linear_model import LogisticRegression
from scipy.stats import wilcoxon
d = pd.read_csv(sys.argv[1]); F = [c for c in d.columns if c.startswith("f")]
K = float(sys.argv[2]) if len(sys.argv) > 2 else 40; N = int(sys.argv[3]) if len(sys.argv) > 3 else 10
B = 8; rng = np.random.default_rng(0)

def causal_z(X, mu0, sd0):
    Z = np.empty_like(X, dtype=float)
    for i in range(len(X)):
        R = X[max(0, i - N):i]; n = len(R)
        m = (R.sum(0) + K * mu0) / (n + K)
        v = (((R - m) ** 2).sum(0) + K * sd0 ** 2) / (n + K)
        Z[i] = (X[i] - m) / np.sqrt(v)
    return Z

gT, gL, accs, maxerr = [], [], [], 0.0
for s in d.subject.unique():
    tr, te = d[d.subject != s], d[d.subject == s].sample(frac=1, random_state=0)
    g = tr.groupby("subject")[F]; mu0, sd0 = g.mean().mean().values, g.std().mean().values
    parts = [x.sample(frac=1, random_state=0) for _, x in tr.groupby("subject")]
    Ztr = np.vstack([causal_z(x[F].values, mu0, sd0) for x in parts])
    ytr = np.concatenate([x.y.values for x in parts])
    kb = KBinsDiscretizer(B, encode="ordinal", strategy="quantile").fit(Ztr)
    oh = lambda Z: np.eye(B)[kb.transform(Z).astype(int)].reshape(len(Z), -1)
    m = LogisticRegression(C=0.3, max_iter=3000).fit(oh(Ztr), ytr)
    W = m.coef_[0].reshape(len(F), B); b = m.intercept_[0]
    Zte = causal_z(te[F].values, mu0, sd0); yte = te.y.values
    bins = kb.transform(Zte).astype(int)
    C = W[np.arange(len(F)), bins]                     # g_k(z_k), n x K
    maxerr = max(maxerr, np.abs(m.decision_function(oh(Zte)) - (b + C.sum(1))).max())
    acc = lambda Cm: (((b + Cm.sum(1)) > 0) == yte).mean()
    r = np.arange(len(C)); top = np.abs(C).argmax(1); low = np.abs(C).argmin(1)
    Ct = C.copy(); Ct[r, top] = 0; Cl = C.copy(); Cl[r, low] = 0
    ra = [acc(np.where(np.arange(len(F)) == rng.integers(0, len(F), len(C))[:, None], 0, C)) for _ in range(5)]
    accs.append(acc(C)); gT.append(100 * (acc(Ct) - np.mean(ra))); gL.append(100 * (acc(Cl) - np.mean(ra)))
print(f"K={K:g} N={N} acc {np.mean(accs):.3f} | sum check max err {maxerr:.2e}")
print(f"top-1 vs random gap {np.mean(gT):+.2f} pts  p={wilcoxon(gT).pvalue:.2g}")
print(f"least vs random gap {np.mean(gL):+.2f} pts  p={wilcoxon(gL).pvalue:.2g}")
