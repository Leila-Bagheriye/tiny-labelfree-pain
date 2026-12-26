# selective_ltt.py - usage: python3 selective_ltt.py probs_feat12_gam_K40_N10_s0.csv 0.93
# Learn-then-Test, fixed sequence from strict to loose. For each held-out person the threshold tau
# is chosen on the other participants only.
import sys
from math import lgamma, log
import numpy as np, pandas as pd

path, TARGET = sys.argv[1], float(sys.argv[2])
COL, DELTA, START = "p_eda", 0.05, 0.10   # START: first threshold must keep >= 10% of training windows
d = pd.read_csv(path)
sub, y, p = d.subject.values, d.y.values, d[COL].values
conf, ok = np.abs(p - 0.5), (p > 0.5) == (y == 1)
GRID = np.round(np.arange(0.49, -0.001, -0.01), 2)
LG = np.array([lgamma(i + 1) for i in range(len(d) + 1)])

def binom_cdf(k, n, q):                    # P(X <= k), X ~ Bin(n, q)
    i = np.arange(k + 1)
    return float(np.exp(LG[n] - LG[i] - LG[n - i] + i * log(q) + (n - i) * log(1 - q)).sum())

def choose_tau(c, good):
    tau = None
    for t in GRID:
        m = c >= t; n = int(m.sum())
        if n < START * len(c): continue     # too few windows for the test to have power
        if binom_cdf(int((~good[m]).sum()), n, 1 - TARGET) > DELTA: break
        tau = t
    return tau                              # None = no threshold passes: abstain on everything

rows, keep = [], np.zeros(len(d), bool)
for s in pd.unique(sub):
    te = sub == s
    tau = choose_tau(conf[~te], ok[~te])
    a = te & (conf >= tau) if tau is not None else np.zeros(len(d), bool)
    keep |= a
    rows.append(dict(subject=s, tau=tau, coverage=a.sum() / te.sum(),
                     cov_pain=a[te & (y == 1)].mean(), cov_base=a[te & (y == 0)].mean(),
                     acc_sel=ok[a].mean() if a.any() else np.nan, acc_all=ok[te].mean()))
r = pd.DataFrame(rows)
err = ~ok[np.argsort(-conf, kind="stable")]
aurc = (np.cumsum(err) / np.arange(1, len(err) + 1)).mean()
print(f"{path}: {len(r)} participants, {len(d)} windows, target {TARGET}")
print(f"full-coverage accuracy {ok.mean():.3f} | AURC {aurc:.3f}")
print(f"coverage {r.coverage.mean():.3f} (pain {r.cov_pain.mean():.3f} / baseline {r.cov_base.mean():.3f})")
print(f"accuracy on answered windows: pooled {ok[keep].mean() if keep.any() else np.nan:.3f}, per participant {r.acc_sel.mean():.3f}")
print(f"participants >= target: {(r.acc_sel >= TARGET).sum()} | coverage < 30%: {(r.coverage < .3).sum()}")
print(f"Pearson r(coverage, full-coverage accuracy) = {r.coverage.corr(r.acc_all):.2f}")
r.to_csv(path.replace(".csv", f"_ltt_{TARGET:.2f}.csv"), index=False)
