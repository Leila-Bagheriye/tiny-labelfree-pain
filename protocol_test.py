# protocol_test.py
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
d = pd.read_csv("feat13.csv"); F = [f"f{i}" for i in range(13)]
def norm(df):   # per-participant z-score, as in the paper
    return df.groupby("subject")[F].transform(lambda c: (c - c.mean()) / (c.std() + 1e-8))
d[F] = norm(d)
grid = [dict(C=c, k=k) for c in [0.01, .1, 1, 10] for k in [3, 6, 9, 13]]
def fit(tr, g): return LogisticRegression(C=g["C"], max_iter=2000).fit(tr[F[:g["k"]]], tr.y)
def acc(m, te, g): return (m.predict(te[F[:g["k"]]]) == te.y).mean()
# (A) MDNet-style: tune on subject-MIXED 10-fold over all data, then report LOSO
kf = KFold(10, shuffle=True, random_state=0)
def cv(g): return np.mean([acc(fit(d.iloc[a], g), d.iloc[b], g) for a, b in kf.split(d)])
gA = max(grid, key=cv); print("mixed-10fold best", gA, round(cv(gA), 3))
S = d.subject.unique()
loA = [acc(fit(d[d.subject != s], gA), d[d.subject == s], gA) for s in S]
# (B) nested LOSO: tune inside training subjects only
loB = []
for s in S:
    tr = d[d.subject != s]; inner = tr.subject.unique()
    def icv(g): return np.mean([acc(fit(tr[tr.subject != v], g), tr[tr.subject == v], g)
                                for v in np.random.default_rng(0).choice(inner, 15, replace=False)])
    g = max(grid, key=icv); loB.append(acc(fit(tr, g), d[d.subject == s], g))
print("LOSO with mixed tuning", round(np.mean(loA), 3), "| nested LOSO", round(np.mean(loB), 3))
print("best-fold (MDNet deploys this)", round(max(acc(fit(d.iloc[a], gA), d.iloc[b], gA) for a, b in kf.split(d)), 3))
