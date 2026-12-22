# selective_ltt.py — usage: python3 selective_ltt.py stacked_trials_v2.csv p_eda 0.93
import sys, numpy as np, pandas as pd
from scipy.stats import binomtest
d = pd.read_csv(sys.argv[1]); col = sys.argv[2]; TARGET = float(sys.argv[3]); ALPHA = 1 - TARGET
GRID = np.linspace(0.49, 0.0, 50)                 # confidence thresholds, high -> low (fixed sequence)
res = []
for s in d.subject.unique():
    tr, te = d[d.subject != s], d[d.subject == s]
    c_tr = (tr[col]-.5).abs().values; e_tr = ((tr[col] > .5) != tr.y).values
    tau = None
    for t in GRID:                                # Learn-then-Test, fixed-sequence testing
        m = c_tr >= t; n = m.sum()
        if n < 20: continue
        if binomtest(int(e_tr[m].sum()), int(n), ALPHA, alternative="less").pvalue > 0.05: break
        tau = t
    tau = GRID[0] if tau is None else tau
    c = (te[col]-.5).abs().values; ok = ((te[col] > .5) == te.y).values; y = te.y.values; m = c >= tau
    res.append(dict(subject=s, tau=tau, coverage=m.mean(),
                    cov_pa4=m[y == 1].mean(), cov_bl1=m[y == 0].mean(),
                    acc_sel=ok[m].mean() if m.any() else np.nan, acc_all=ok.mean()))
r = pd.DataFrame(res)
# risk-coverage curve and AURC on pooled out-of-subject predictions
c = (d[col]-.5).abs().values; err = ((d[col] > .5) != d.y).values
o = np.argsort(-c); risk = np.cumsum(err[o]) / np.arange(1, len(o)+1); aurc = risk.mean()
print(r[["coverage", "cov_pa4", "cov_bl1", "acc_sel", "acc_all"]].describe().round(3))
print(f"AURC {aurc:.4f} | participants acc_sel>={TARGET}: {(r.acc_sel >= TARGET).sum()}/{len(r)}"
      f" | coverage <0.3: {(r.coverage < .3).sum()} participants")
# who is abstained on: low responders?
print("corr(coverage, full-coverage acc) =", round(r[["coverage", "acc_all"]].corr().iloc[0, 1], 3))
r.to_csv(f"selective_ltt_{col}_{TARGET}.csv", index=False)
