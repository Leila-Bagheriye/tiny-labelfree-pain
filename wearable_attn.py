"""Temporal-attention model for raw wearable signals, LOSO, faithfulness test, optional INT8 weights.
  python wearable_attn.py --dataset biovid   --channels gsr             --out attn_biovid_eda.json
  python wearable_attn.py --dataset biovid   --channels gsr ecg emg     --out attn_biovid_3ch.json
  python wearable_attn.py --dataset pmed_bal --channels Eda_RB --win 10 --out attn_pmbal_RB.json
  python wearable_attn.py --dataset biovid   --channels gsr --wq 8      --out attn_biovid_eda_int8.json
"""
import json, argparse, time
import numpy as np, torch, torch.nn as nn
from sklearn.metrics import balanced_accuracy_score
from wearable_data import load

p = argparse.ArgumentParser()
p.add_argument("--dataset", choices=["biovid", "pmed", "pmed_bal"], required=True)
p.add_argument("--channels", nargs="+", required=True)
p.add_argument("--rate", type=int, default=16)
p.add_argument("--win", type=float, default=5.5)
p.add_argument("--epochs", type=int, default=40)
p.add_argument("--hidden", type=int, default=16)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--wq", type=int, default=0, help="8 = quantise weights to int8 after training")
p.add_argument("--max_subjects", type=int, default=0)
p.add_argument("--out", default="attn.json")
a = p.parse_args()
torch.manual_seed(a.seed); np.random.seed(a.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
X, y, s = load(a.dataset, a.channels, a.rate, a.win)
C, T = X.shape[1], X.shape[2]

class AttnNet(nn.Module):
    def __init__(m, C, H):
        super().__init__()
        m.ch = nn.Parameter(torch.zeros(C))
        m.enc = nn.Sequential(nn.Conv1d(C, H, 5, padding=2, padding_mode="replicate"), nn.GELU(),
                              nn.Conv1d(H, H, 5, padding=2, padding_mode="replicate"), nn.GELU())
        m.att = nn.Conv1d(H, 1, 1); m.fc = nn.Linear(H, 2)
    def forward(m, x, mask=None):
        wc = torch.softmax(m.ch, 0)
        h = m.enc(x * wc[None, :, None] * x.shape[1])
        e = m.att(h).squeeze(1)
        if mask is not None: e = e.masked_fill(mask, -1e9)
        at = torch.softmax(e, 1)
        return m.fc((h * at[:, None]).sum(2)), at, wc

def quantise_(m, bits):                       # symmetric per-tensor weight quantisation (fake-quant)
    q = 2 ** (bits - 1) - 1
    with torch.no_grad():
        for prm in m.parameters():
            sc = prm.abs().max() / q
            if sc > 0: prm.copy_(torch.round(prm / sc) * sc)

SUBJ = np.unique(s)[: a.max_subjects] if a.max_subjects else np.unique(s)
k = max(1, T // 4); rng = np.random.default_rng(a.seed); res = []; t0 = time.time()
prof = {0: [], 1: []}; keep = {"att": [], "y": [], "subj": [], "x": [], "p": []}
for u in SUBJ:
    tr, te = s != u, s == u
    if len(set(y[te])) < 2: continue
    m = AttnNet(C, a.hidden).to(dev); opt = torch.optim.AdamW(m.parameters(), 3e-3, weight_decay=1e-3)
    Xt, yt = torch.tensor(X[tr], device=dev), torch.tensor(y[tr], device=dev)
    for ep in range(a.epochs):
        perm = torch.randperm(len(Xt), device=dev)
        for b in range(0, len(perm), 128):
            i = perm[b:b + 128]; loss = nn.functional.cross_entropy(m(Xt[i])[0], yt[i])
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    if a.wq: quantise_(m, a.wq)
    xe = torch.tensor(X[te], device=dev); ye = y[te]
    with torch.no_grad():
        out, at, wc = m(xe); pred = out.argmax(1).cpu().numpy()
        accof = lambda o: float((o[0].argmax(1).cpu().numpy() == ye).mean())
        def maskof(idx): return torch.zeros_like(at, dtype=torch.bool).scatter_(1, idx, True)
        top = maskof(at.topk(k, 1).indices); least = maskof((-at).topk(k, 1).indices)
        rnds = [maskof(torch.tensor(np.stack([rng.choice(T, k, replace=False) for _ in range(len(at))]), device=dev))
                for _ in range(5)]
        def inmask(mk):                     # input masking: replace masked steps by the mean of the kept steps
            mm = mk[:, None, :].expand_as(xe); keep_ = (~mm).float()
            fill = (xe * keep_).sum(2, keepdim=True) / keep_.sum(2, keepdim=True)
            return torch.where(mm, fill.expand_as(xe), xe)
        acc_top = accof(m(xe, top)); acc_least = accof(m(xe, least))
        rnd_accs = [accof(m(xe, r)) for r in rnds]; acc_rnd = float(np.mean(rnd_accs)); rnd_sd = float(np.std(rnd_accs))
        acc_top_in = accof(m(inmask(top))); acc_rnd_in = float(np.mean([accof(m(inmask(r))) for r in rnds]))
        prob = torch.softmax(out, 1)[:, 1].cpu().numpy()

    A = at.cpu().numpy()
    for c in (0, 1): prof[c].append(A[ye == c].mean(0))
    keep["att"].append(A); keep["y"].append(ye); keep["subj"].append(np.full(len(ye), str(u)))
    keep["x"].append(X[te][:, 0]); keep["p"].append(prob)
    res.append({"subject": str(u), "acc": float((pred == ye).mean()),"acc_least_removed": acc_least, "rand_sd": rnd_sd,
                "acc_top_inmask": acc_top_in, "acc_rand_inmask": acc_rnd_in,
 "bacc": float(balanced_accuracy_score(ye, pred)),
                "acc_top_removed": acc_top, "acc_rand_removed": acc_rnd,
                "channel_weights": wc.cpu().numpy().round(3).tolist()})
    print(f"{u} acc {res[-1]['acc']:.3f} bacc {res[-1]['bacc']:.3f} top {acc_top:.3f} rand {acc_rnd:.3f} ({time.time()-t0:.0f}s)", flush=True)

from scipy.stats import wilcoxon
acc = np.array([r["acc"] for r in res]); gt = np.array([r["acc_top_removed"] - r["acc_rand_removed"] for r in res])
summ = {"dataset": a.dataset, "channels": a.channels, "rate_Hz": a.rate, "win_s": a.win, "steps": T, "wq": a.wq,
        "participants": len(res), "acc_mean": float(acc.mean()), "acc_std": float(acc.std()),
        "bacc_mean": float(np.mean([r["bacc"] for r in res])),
        "acc_top_removed": float(np.mean([r["acc_top_removed"] for r in res])),
        "acc_rand_removed": float(np.mean([r["acc_rand_removed"] for r in res])),
        "faith_gap_points": float(100 * gt.mean()),
        "faith_wilcoxon_p": float(wilcoxon(gt[gt != 0]).pvalue) if (gt != 0).any() else 1.0,
        "channel_weights_mean": np.mean([r["channel_weights"] for r in res], 0).round(3).tolist(),
        "temporal_profile_pain": np.mean(prof[1], 0).round(4).tolist(),
        "temporal_profile_nopain": np.mean(prof[0], 0).round(4).tolist(),
        "peak_time_pain_s": float(np.argmax(np.mean(prof[1], 0)) / a.rate),
        "n_params": int(sum(q.numel() for q in AttnNet(C, a.hidden).parameters())), "folds": res}
def wp(v): v = np.asarray(v); return float(wilcoxon(v[v != 0]).pvalue) if (v != 0).any() else 1.0
gl = np.array([r["acc_least_removed"] - r["acc_rand_removed"] for r in res])
gi = np.array([r["acc_top_inmask"] - r["acc_rand_inmask"] for r in res])
summ.update(acc_least_removed=float(np.mean([r["acc_least_removed"] for r in res])),
            least_gap_points=float(100 * gl.mean()), least_p=wp(gl),
            rand_sd_mean_points=float(100 * np.mean([r["rand_sd"] for r in res])),
            inmask_gap_points=float(100 * gi.mean()), inmask_p=wp(gi))

json.dump(summ, open(a.out, "w"), indent=2)
np.savez_compressed(a.out.replace(".json", "_trials.npz"), **{kk: np.concatenate(v) for kk, v in keep.items()},
                    prof_subj_pain=np.array(prof[1]), prof_subj_nopain=np.array(prof[0]), rate=a.rate)
print(json.dumps({k_: v for k_, v in summ.items() if k_ not in ("folds", "temporal_profile_pain", "temporal_profile_nopain")}, indent=2))
