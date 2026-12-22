# protocol_cnn.py  — usage: python3 protocol_cnn.py [mixed|nested]
import sys, numpy as np, torch, torch.nn as nn
from sklearn.model_selection import KFold
torch.set_num_threads(8); dev = "cuda" if torch.cuda.is_available() else "cpu"
D = np.load("eda16.npz"); X, Y, S = D["X"], D["y"], D["subject"]
# per-trial baseline: subtract first second (16 samples), as in the paper
X = X - X[:, :16].mean(1, keepdims=True)
GRID = [dict(f=f, k=k, lr=lr) for f in (16, 64, 128) for k in (3, 7) for lr in (1e-3, 3e-3)]

def net(g):
    f, k = g["f"], g["k"]
    return nn.Sequential(nn.Conv1d(1, f, k, padding=k//2), nn.BatchNorm1d(f), nn.ReLU(), nn.MaxPool1d(2),
                         nn.Conv1d(f, f, k, padding=k//2), nn.BatchNorm1d(f), nn.ReLU(),
                         nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(f, 2)).to(dev)

def train_eval(tr, te, g, ep=40, seed=0):
    torch.manual_seed(seed)
    mu, sd = X[tr].mean(), X[tr].std() + 1e-8
    xt = torch.tensor((X[tr]-mu)/sd)[:, None].to(dev); yt = torch.tensor(Y[tr]).to(dev)
    xv = torch.tensor((X[te]-mu)/sd)[:, None].to(dev)
    m = net(g); opt = torch.optim.Adam(m.parameters(), g["lr"], weight_decay=1e-4)
    for _ in range(ep):
        m.train()
        for i in torch.randperm(len(xt)).split(64):
            opt.zero_grad(); nn.functional.cross_entropy(m(xt[i]), yt[i]).backward(); opt.step()
    m.eval()
    with torch.no_grad(): p = m(xv).argmax(1).cpu().numpy()
    return (p == Y[te]).mean()

subs = np.unique(S)
def loso(g):
    return np.mean([train_eval(np.where(S != s)[0], np.where(S == s)[0], g) for s in subs])

if sys.argv[1] == "mixed":            # MDNet-style: tune on subject-mixed 10-fold
    kf = KFold(10, shuffle=True, random_state=0); idx = np.arange(len(Y))
    res = {}
    for g in GRID:
        accs = [train_eval(a, b, g) for a, b in kf.split(idx)]
        res[str(g)] = (np.mean(accs), max(accs)); print(g, round(np.mean(accs),3), "best fold", round(max(accs),3), flush=True)
    gbest = eval(max(res, key=lambda k: res[k][0]))
    print("MIXED 10-fold best", gbest, "mean", round(res[str(gbest)][0],3), "best-fold", round(res[str(gbest)][1],3))
    print("LOSO with mixed-tuned hyperparameters", round(loso(gbest), 3))
else:                                  # nested LOSO: tune on training subjects only
    rng = np.random.default_rng(0); out = []
    for s in subs:
        trs = subs[subs != s]; val = rng.choice(trs, 15, replace=False)
        inner = np.where(np.isin(S, trs) & ~np.isin(S, val))[0]; vidx = np.where(np.isin(S, val))[0]
        g = max(GRID, key=lambda g: train_eval(inner, vidx, g, ep=25))
        out.append(train_eval(np.where(S != s)[0], np.where(S == s)[0], g)); print(s, round(out[-1],3), flush=True)
    print("NESTED LOSO", round(np.mean(out), 3))
