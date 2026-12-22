"""LAST-style spiking detector (after Hens, Dehshibi, Bagheriye et al., IEEE TNSRE 2025).
Learnable-threshold spike encoder + recurrent LIF network, LOSO, class-balanced.
Usage: python snn_last.py --dataset biovid --channels gsr --seed 0 --out last_biovid_s0.json
       python snn_last.py --dataset pmed  --channels Eda_E4 --seed 0 --out last_pmed_s0.json
"""
import json, argparse, time
import numpy as np, torch, torch.nn as nn
from sklearn.metrics import balanced_accuracy_score
from wearable_data import load

p = argparse.ArgumentParser()
p.add_argument("--dataset", default="biovid"); p.add_argument("--channels", nargs="+", default=["gsr"])
p.add_argument("--rate", type=int, default=16); p.add_argument("--win", type=float, default=5.5)
p.add_argument("--feat", type=int, default=64)     # dense width l
p.add_argument("--psi", type=int, default=2)       # spikes allowed per step
p.add_argument("--hidden", type=int, default=32)   # recurrent LIF units
p.add_argument("--alpha", type=float, default=5.0) # surrogate slope (annealed x4)
p.add_argument("--lam", type=float, default=1e-3)  # sparsity weight
p.add_argument("--epochs", type=int, default=40); p.add_argument("--seed", type=int, default=0)
p.add_argument("--max_subjects", type=int, default=0); p.add_argument("--out", default="last.json")
a = p.parse_args()
torch.manual_seed(a.seed); np.random.seed(a.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"

X, y, s = load(a.dataset, a.channels, rate=a.rate, win=a.win)   # X: (N, T, C)
X = np.asarray(X, np.float32); y = np.asarray(y, np.int64); s = np.asarray(s)
if X.ndim == 2: X = X[:, :, None]
N, T, C = X.shape
print(f"{a.dataset}: N={N} T={T} C={C} pain={y.sum()} chance={max(y.mean(),1-y.mean()):.3f}")

class Spike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v): ctx.save_for_backward(v); return (v > 0).float()
    @staticmethod
    def backward(ctx, g):
        v, = ctx.saved_tensors; return g / (1 + 10 * v.abs()) ** 2

class LAST(nn.Module):
    def __init__(s_):
        super().__init__()
        s_.enc = nn.Sequential(nn.Linear(T*C, a.feat), nn.Dropout(0.2), nn.ReLU(), nn.BatchNorm1d(a.feat),
                               nn.Linear(a.feat, a.feat), nn.Dropout(0.2), nn.ReLU(), nn.BatchNorm1d(a.feat))
        s_.up = nn.Linear(a.feat, T*C)                         # back to time axis (omega*c)
        s_.phi = nn.Parameter(torch.empty(T*C*a.psi).uniform_(0.1, 1.0))  # learnable thresholds
        s_.alpha = a.alpha
    def forward(s_, x):
        z = s_.up(s_.enc(x.flatten(1)))                        # (B, T*C)
        h = z.repeat_interleave(a.psi, 1)                      # Eq. 1
        soft = torch.sigmoid(s_.alpha * (h - s_.phi))          # Eq. 2 surrogate
        hard = (soft > 0.5).float()
        b = hard + soft - soft.detach()                        # straight-through binary spikes
        return b.view(-1, T, C, a.psi).flatten(2), z           # (B, T, C*psi)

class RLIF(nn.Module):
    def __init__(s_, nin):
        super().__init__()
        s_.w = nn.Linear(nin, a.hidden); s_.r = nn.Linear(a.hidden, a.hidden, bias=False)
        s_.beta = nn.Parameter(torch.full((a.hidden,), 0.9)); s_.out = nn.Linear(a.hidden, 2)
    def forward(s_, b):
        B = b.shape[0]; v = torch.zeros(B, a.hidden, device=b.device); o = torch.zeros_like(v)
        acc = 0; nsp = 0
        for t in range(b.shape[1]):
            v = s_.beta.clamp(0, 1) * v + s_.w(b[:, t]) + s_.r(o) - o
            o = Spike.apply(v - 1.0); acc = acc + o; nsp = nsp + o.sum(1)
        return s_.out(acc / b.shape[1]), nsp

def run_fold(tr, te):
    mu = X[tr].mean((0, 1)); sd = X[tr].std((0, 1)) + 1e-6
    xt = torch.tensor((X[tr]-mu)/sd).to(dev); yt = torch.tensor(y[tr]).to(dev)
    xe = torch.tensor((X[te]-mu)/sd).to(dev)
    enc = LAST().to(dev); net = RLIF(C*a.psi).to(dev)
    opt = torch.optim.Adam(list(enc.parameters())+list(net.parameters()), 2e-3)
    w = torch.tensor([1/(1-y[tr].mean()), 1/y[tr].mean()], dtype=torch.float32, device=dev)
    lossf = nn.CrossEntropyLoss(weight=w / w.sum() * 2)        # class-balanced
    for ep in range(a.epochs):
        enc.alpha = a.alpha * (1 + 3 * ep / max(1, a.epochs - 1))   # anneal toward a step
        enc.train(); net.train(); perm = torch.randperm(len(xt), device=dev)
        for i in range(0, len(xt), 128):
            idx = perm[i:i+128]
            if len(idx) < 2: continue
            b, z = enc(xt[idx]); logit, _ = net(b)
            sparsity = (b.mean() - 0.1).abs()                  # keep spike rate low (L_S, simplified)
            loss = lossf(logit, yt[idx]) + a.lam * 100 * sparsity
            opt.zero_grad(); loss.backward(); opt.step()
    enc.eval(); net.eval()
    with torch.no_grad():
        b, _ = enc(xe); logit, nsp = net(b)
        pred = logit.argmax(1).cpu().numpy()
        in_sp = b.sum((1, 2)).mean().item(); hid_sp = nsp.mean().item()
    sops = in_sp * a.hidden + hid_sp * (a.hidden + 2)
    return pred, sops

subs = sorted(set(s))
if a.max_subjects: subs = subs[:a.max_subjects]
folds = []; t0 = time.time()
for k, sub in enumerate(subs):
    te = np.where(s == sub)[0]; tr = np.where(s != sub)[0]
    pred, sops = run_fold(tr, te)
    acc = float((pred == y[te]).mean())
    bacc = float(balanced_accuracy_score(y[te], pred)) if len(set(y[te])) > 1 else acc
    folds.append(dict(subject=str(sub), acc=acc, bacc=bacc, sops=sops))
    print(f"{k+1}/{len(subs)} {sub} acc {acc:.3f} bacc {bacc:.3f} sops {sops:.0f} ({time.time()-t0:.0f}s)", flush=True)

res = dict(dataset=a.dataset, channels=a.channels, seed=a.seed, rate_Hz=a.rate, steps=T,
           psi=a.psi, hidden=a.hidden, participants=len(folds),
           chance_majority=float(max(y.mean(), 1-y.mean())),
           acc_mean=float(np.mean([f["acc"] for f in folds])), acc_std=float(np.std([f["acc"] for f in folds])),
           bacc_mean=float(np.mean([f["bacc"] for f in folds])),
           sops_per_decision=float(np.mean([f["sops"] for f in folds])),
           dense_macs_same_layers=int(T*C*a.feat + a.feat*a.feat + a.feat*T*C + T*(C*a.psi*a.hidden + a.hidden**2)),
           folds=folds)
json.dump(res, open(a.out, "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "folds"}, indent=1))
